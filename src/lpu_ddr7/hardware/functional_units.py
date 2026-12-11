"""Spatial SIMD execution slices: SXM (shuffle/transpose/dequant), MXM (systolic matrix), and VXM (vector ALU)."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple
import numpy as np

from ..config import SLICE_MXM, SLICE_SXM, SLICE_VXM
from ..errors import DeterministicHazardError
from ..isa.instructions import MXMOp, StreamDir, SXMOp, VXMOp
from .stream_fabric import StreamFabric


class SXMUnit:
    """
    Slice 2: Switch & Shuffle Execution Module with on-chip W×W transpose buffer
    and zero-extra-latency in-flight FP8/INT8 online dequantizer (`vec * dequant_scale`).
    """

    def __init__(self, tile_width: int = 8):
        self.tile_width = tile_width
        self.transpose_buf = np.zeros((tile_width, tile_width), dtype=np.float64)

    def execute(
        self, cycle: int, op: SXMOp, fabric: StreamFabric
    ) -> Tuple[str, Optional[Tuple[StreamDir, int, np.ndarray]]]:
        if op.kind == "ROUTE":
            vec = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_SXM)
            return "R", (op.out_dir, op.out_stream, vec)
        if op.kind == "DEQUANT_ROUTE":
            q_vec = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_SXM)
            return "D", (op.out_dir, op.out_stream, q_vec * op.dequant_scale)
        if op.kind == "TRANSPOSE_LOAD":
            vec = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_SXM)
            self.transpose_buf[op.index, :] = vec
            return "i", None
        if op.kind == "TRANSPOSE_EMIT":
            col = self.transpose_buf[:, op.index].copy() * op.dequant_scale
            sym = "d" if op.dequant_scale != 1.0 else "T"
            return sym, (op.out_dir, op.out_stream, col)
        raise ValueError(f"Unknown SXMOp kind: {op.kind}")


class MXMUnit:
    """Slice 3: Matrix Execution Module with dual Ping-Pong weight banks and fixed pipeline depth."""

    def __init__(self, tile_width: int = 8, latency: int = 3):
        self.tile_width = tile_width
        self.latency = latency
        self.weight_banks = [
            np.zeros((tile_width, tile_width), dtype=np.float64),
            np.zeros((tile_width, tile_width), dtype=np.float64),
        ]
        self.pipeline: List[Tuple[int, StreamDir, int, np.ndarray]] = []

    def reset_pipeline(self) -> None:
        self.pipeline.clear()

    def execute(self, cycle: int, op: MXMOp, fabric: StreamFabric) -> str:
        if op.kind == "INSTALL_WEIGHT":
            vec = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_MXM)
            self.weight_banks[op.weight_bank][op.row, :] = vec
            return "L"
        if op.kind == "MATVEC":
            act = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_MXM)
            out_vec = act @ self.weight_banks[op.weight_bank]
            inject_cycle = cycle + self.latency - 1
            self.pipeline.append((inject_cycle, op.out_dir, op.out_stream, out_vec))
            return "M"
        raise ValueError(f"Unknown MXMOp kind: {op.kind}")

    def pop_completed_outputs(self, cycle: int) -> List[Tuple[StreamDir, int, np.ndarray]]:
        ready = []
        remaining = []
        for inj_c, o_dir, o_sid, o_vec in self.pipeline:
            if inj_c == cycle:
                ready.append((o_dir, o_sid, o_vec))
            else:
                remaining.append((inj_c, o_dir, o_sid, o_vec))
        self.pipeline = remaining
        return ready

    def assert_drained(self) -> None:
        if self.pipeline:
            raise DeterministicHazardError("Program terminated before MXM pipeline drained")


class VXMUnit:
    """
    Slice 4: Vector Execution Module with local accumulator register file,
    post-GEMV INT8×INT8 online dequantization scaling, fused SwiGLU Fwd/Bwd,
    Causal / Arbitrary Speculative Tree-Bitmask Online Softmax registers, and
    Distributed Context-Parallel Online LogSumExp (`(m, l)`) Merge ALU!
    """

    def __init__(self, tile_width: int = 8, num_vregs: int = 128):
        self.tile_width = tile_width
        self.regs = np.zeros((num_vregs, tile_width), dtype=np.float64)
        self.softmax_m = np.full(tile_width, -np.inf, dtype=np.float64)
        self.softmax_l = np.zeros(tile_width, dtype=np.float64)
        self.softmax_alpha = np.zeros(tile_width, dtype=np.float64)
        # Distributed Context-Parallel Ring / Tree LSE reduction state
        self.lse_remote_m = np.full(tile_width, -np.inf, dtype=np.float64)
        self.lse_alpha_local = np.zeros(tile_width, dtype=np.float64)
        self.lse_alpha_remote = np.zeros(tile_width, dtype=np.float64)

    def execute(
        self, cycle: int, op: VXMOp, fabric: StreamFabric
    ) -> Tuple[str, Optional[Tuple[StreamDir, int, np.ndarray]]]:
        if op.kind == "ACC":
            vec = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_VXM) * op.dequant_scale
            if op.clear:
                self.regs[op.vreg_dst, :] = vec
            else:
                self.regs[op.vreg_dst, :] += vec
            sym = "q" if op.dequant_scale != 1.0 else "A"
            if op.out_dir is not None and op.out_stream is not None:
                return sym, (op.out_dir, op.out_stream, self.regs[op.vreg_dst, :].copy())
            return sym, None

        if op.kind == "LOAD_VREG":
            vec = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_VXM)
            self.regs[op.vreg_dst, :] = vec
            return "l", None

        if op.kind == "EMIT_VREG":
            return "e", (op.out_dir, op.out_stream, self.regs[op.vreg_dst, :].copy())

        if op.kind == "CLEAR_ONLINE_STATE":
            self.softmax_m.fill(-np.inf)
            self.softmax_l.fill(0.0)
            self.softmax_alpha.fill(0.0)
            return "c", None

        if op.kind == "EMIT_SOFTMAX_M":
            return "m", (op.out_dir, op.out_stream, self.softmax_m.copy())

        if op.kind == "EMIT_SOFTMAX_L":
            return "s", (op.out_dir, op.out_stream, self.softmax_l.copy())

        if op.kind == "LOAD_SOFTMAX_M":
            self.softmax_m[:] = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_VXM)
            return "m", None

        if op.kind == "LOAD_SOFTMAX_L":
            self.softmax_l[:] = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_VXM)
            return "s", None

        if op.kind == "LSE_LOAD_REMOTE_M":
            self.lse_remote_m[:] = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_VXM)
            return "r", None

        if op.kind == "LSE_PREP_REMOTE_L":
            rem_l = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_VXM)
            for idx in range(self.tile_width):
                m_loc = float(self.softmax_m[idx])
                l_loc = float(self.softmax_l[idx])
                m_rem = float(self.lse_remote_m[idx])
                l_rem = float(rem_l[idx])
                if l_loc <= 0.0 and l_rem <= 0.0:
                    self.softmax_m[idx] = -np.inf
                    self.softmax_l[idx] = 0.0
                    self.lse_alpha_local[idx] = 0.0
                    self.lse_alpha_remote[idx] = 0.0
                elif l_rem <= 0.0:
                    self.lse_alpha_local[idx] = 1.0
                    self.lse_alpha_remote[idx] = 0.0
                elif l_loc <= 0.0:
                    self.softmax_m[idx] = m_rem
                    self.softmax_l[idx] = l_rem
                    self.lse_alpha_local[idx] = 0.0
                    self.lse_alpha_remote[idx] = 1.0
                else:
                    m_new = max(m_loc, m_rem)
                    w_loc = l_loc * math.exp(m_loc - m_new)
                    w_rem = l_rem * math.exp(m_rem - m_new)
                    l_new = w_loc + w_rem
                    self.softmax_m[idx] = m_new
                    self.softmax_l[idx] = l_new
                    self.lse_alpha_local[idx] = w_loc / l_new
                    self.lse_alpha_remote[idx] = w_rem / l_new
            return "Z", None

        if op.kind == "LSE_MERGE_VEC":
            rem_u = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_VXM)
            r = op.row_idx
            merged = self.lse_alpha_local[r] * self.regs[op.vreg_dst, :] + self.lse_alpha_remote[r] * rem_u
            self.regs[op.vreg_dst, :] = merged
            if op.out_dir is not None and op.out_stream is not None:
                return "M", (op.out_dir, op.out_stream, merged.copy())
            return "M", None

        if op.kind == "SILU_MUL_EMIT":
            g = self.regs[op.vreg_dst, :]
            u = self.regs[op.vreg_src2, :]
            silu_g = g / (1.0 + np.exp(-g))
            return "S", (op.out_dir, op.out_stream, silu_g * u)

        if op.kind == "SWIGLU_BWD_DU_EMIT":
            dh = self.regs[op.vreg_dst, :]
            g = self.regs[op.vreg_src2, :]
            silu_g = g / (1.0 + np.exp(-g))
            return "b", (op.out_dir, op.out_stream, dh * silu_g)

        if op.kind == "SWIGLU_BWD_DG_EMIT":
            dh = self.regs[op.vreg_dst, :]
            g = self.regs[op.vreg_src2, :]
            u = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_VXM)
            sig = 1.0 / (1.0 + np.exp(-g))
            dsilu = sig * (1.0 + g * (1.0 - sig))
            return "g", (op.out_dir, op.out_stream, dh * u * dsilu)

        if op.kind == "ONLINE_SOFTMAX":
            r = op.row_idx
            if op.clear:
                self.softmax_m[r] = -np.inf
                self.softmax_l[r] = 0.0
                self.softmax_alpha[r] = 0.0

            scores = self.regs[op.vreg_dst, :].copy() * op.scale
            if op.tree_bitmask is not None:
                for k in range(self.tile_width):
                    if ((op.tree_bitmask >> k) & 1) == 0:
                        scores[k] = -np.inf
            elif op.causal:
                for k in range(self.tile_width):
                    if op.kv_base_pos + k > op.query_pos:
                        scores[k] = -np.inf

            m_old = self.softmax_m[r]
            block_max = float(np.max(scores))
            if block_max == -np.inf:
                alpha = 0.0 if op.clear else 1.0
                p_vec = np.zeros(self.tile_width, dtype=np.float64)
                self.softmax_alpha[r] = alpha
            else:
                m_new = max(m_old, block_max)
                alpha = 0.0 if (op.clear or m_old == -np.inf) else float(np.exp(m_old - m_new))
                p_vec = np.where(np.isfinite(scores), np.exp(scores - m_new), 0.0)
                self.softmax_l[r] = alpha * self.softmax_l[r] + float(np.sum(p_vec))
                self.softmax_m[r] = m_new
                self.softmax_alpha[r] = alpha
            return "P", (op.out_dir, op.out_stream, p_vec)

        if op.kind == "ONLINE_ACC":
            pv_vec = fabric.consume(cycle, op.in_dir, op.in_stream, SLICE_VXM)
            alpha = 0.0 if op.clear else self.softmax_alpha[op.row_idx]
            self.regs[op.vreg_dst, :] = alpha * self.regs[op.vreg_dst, :] + pv_vec
            return "U", None

        if op.kind == "ONLINE_NORM_EMIT":
            denom = self.softmax_l[op.row_idx]
            if denom > 0.0:
                normed = self.regs[op.vreg_dst, :] / denom
            else:
                normed = np.zeros(self.tile_width, dtype=np.float64)
            return "N", (op.out_dir, op.out_stream, normed)

        raise ValueError(f"Unknown VXMOp kind: {op.kind}")
