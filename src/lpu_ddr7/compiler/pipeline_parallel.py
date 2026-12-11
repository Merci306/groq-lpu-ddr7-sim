"""Multi-Chip Deterministic Pipeline Parallel Compiler (Micro-Batch Inference, GPipe, and 1F1B) + Multi-Layer TP."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from ..config import C2CConfig, ChipConfig, DDR7Config
from ..hardware.cluster import LPUClusterSimulator
from ..isa.bundle import VLIWBundle
from ..isa.instructions import C2COp
from ..quantization import PrecisionMode
from .ir import SwiGLUGraphIR, numpy_swiglu_reference
from .layout_pass import DDR7LayoutPass
from .scheduler import CycleExactScheduler


@dataclass
class MultiLayerSwiGLUIR:
    """
    Chained `L`-layer SwiGLU block (`K == D` across layers) evaluated over `M` micro-batches.
    Optionally carries `grad_outputs` (`dL/dY^{(L-1)}`) for exact `1F1B` / `GPipe` analytical backpropagation.
    """

    layers: List[SwiGLUGraphIR]
    microbatches: List[np.ndarray]
    grad_outputs: Optional[List[np.ndarray]] = None

    def __post_init__(self) -> None:
        if not self.layers:
            raise ValueError("MultiLayerSwiGLUIR requires at least 1 layer")
        if not self.microbatches:
            raise ValueError("MultiLayerSwiGLUIR requires at least 1 micro-batch")
        d_dim = self.layers[0].w_gate.shape[0]
        for idx, lyr in enumerate(self.layers):
            k_l, n_l = lyr.w_gate.shape
            d_l, n_l2 = lyr.w_down_t.shape
            if k_l != d_dim or d_l != d_dim or n_l != n_l2:
                raise ValueError(f"Layer {idx} shape mismatch for chained residual/MLP stack")
        for mb in self.microbatches:
            if mb.shape[1] != d_dim:
                raise ValueError(f"Micro-batch feature dim {mb.shape[1]} != model dim {d_dim}")


def numpy_multilayer_forward_reference(ir: MultiLayerSwiGLUIR) -> List[np.ndarray]:
    """Exact FP64 NumPy reference forward outputs `[Y_0, ..., Y_{M-1}]` across all `L` layers."""
    outputs: List[np.ndarray] = []
    for x_mb in ir.microbatches:
        act = x_mb.astype(np.float64).copy()
        for lyr in ir.layers:
            step_ir = SwiGLUGraphIR(x=act, w_gate=lyr.w_gate, w_up=lyr.w_up, w_down_t=lyr.w_down_t)
            act = numpy_swiglu_reference(step_ir)
        outputs.append(act)
    return outputs


def numpy_multilayer_backward_reference(ir: MultiLayerSwiGLUIR) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Exact FP64 analytical chain-rule forward + backward reference across all `L` SwiGLU layers.
    Returns `(final_outputs, input_gradients_dX0)` for all `M` micro-batches.
    """
    if ir.grad_outputs is None or len(ir.grad_outputs) != len(ir.microbatches):
        raise ValueError("grad_outputs must provide one upstream gradient matrix per micro-batch")

    fwd_outs: List[np.ndarray] = []
    bwd_dx0: List[np.ndarray] = []

    for x_mb, dy_top in zip(ir.microbatches, ir.grad_outputs):
        act = x_mb.astype(np.float64).copy()
        saved_gu: List[Tuple[np.ndarray, np.ndarray]] = []
        for lyr in ir.layers:
            g = act @ lyr.w_gate
            u = act @ lyr.w_up
            saved_gu.append((g, u))
            silu_g = g / (1.0 + np.exp(-g))
            hid = silu_g * u
            act = hid @ lyr.w_down_t.T
        fwd_outs.append(act)

        dy = dy_top.astype(np.float64).copy()
        for l_idx in range(len(ir.layers) - 1, -1, -1):
            lyr = ir.layers[l_idx]
            g, u = saved_gu[l_idx]
            dh = dy @ lyr.w_down_t
            sig = 1.0 / (1.0 + np.exp(-g))
            silu_g = g * sig
            dsilu = sig * (1.0 + g * (1.0 - sig))
            du = dh * silu_g
            dg = dh * u * dsilu
            dy = dg @ lyr.w_gate.T + du @ lyr.w_up.T
        bwd_dx0.append(dy)

    return fwd_outs, bwd_dx0


@dataclass
class _ChipTimelineState:
    scheduler: CycleExactScheduler
    slot_min_next_arrival: Dict[str, int] = field(default_factory=lambda: {"W_PING": 0, "W_PONG": 0})
    slot_earliest_issue: Dict[str, int] = field(default_factory=lambda: {"W_PING": 0, "W_PONG": 0})
    mxm_bank_free_for_iw: Dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0})
    compute_cursor: int = 0
    weight_task_idx: int = 0


class PipelineParallelCompiler:
    """
    Deterministic Multi-Chip Pipeline Parallel VLIW Compiler (`PP = 1, 2, 4, 8, ...`).
    Supports:
    - `inference_microbatch`: Streaming `M`-microbatch forward pipeline with Ping-Pong C2C `MEM0` activation buffers
      and DDR7 weight-prefetch overlap during C2C hop traversal.
    - `1f1b`: Megatron-style Warmup -> Steady-State 1F1B -> Cooldown forward+backward schedule with
      `O(PP - stage)` bounded on-chip saved activation SRAM slots and hardware `MEM1` tag enforcement.
    - `gpipe`: All-Forward then All-Backward baseline requiring `O(M)` saved activation SRAM slots on Stage 0.
    """

    def __init__(
        self,
        pp_degree: int,
        ddr7_cfg: Optional[DDR7Config] = None,
        chip_cfg: Optional[ChipConfig] = None,
        c2c_cfg: Optional[C2CConfig] = None,
    ):
        if pp_degree < 1:
            raise ValueError(f"pp_degree must be >= 1, got {pp_degree}")
        self.pp_degree = pp_degree
        self.chip_cfg = chip_cfg or ChipConfig()
        self.ddr7_cfg = ddr7_cfg or DDR7Config()
        self.c2c_cfg = c2c_cfg or C2CConfig()
        self.layout_pass = DDR7LayoutPass(self.chip_cfg, self.ddr7_cfg)

    def _init_states_and_map_weights(
        self,
        ir: MultiLayerSwiGLUIR,
        cluster: LPUClusterSimulator,
        precision: PrecisionMode,
    ) -> Tuple[List[_ChipTimelineState], List[List[Dict[str, List[List[str]]]]]]:
        num_layers = len(ir.layers)
        if num_layers % self.pp_degree != 0:
            raise ValueError(f"num_layers={num_layers} must be divisible by pp_degree={self.pp_degree}")
        layers_per_stage = num_layers // self.pp_degree
        w = self.chip_cfg.tile_width

        states: List[_ChipTimelineState] = []
        stage_tmaps: List[List[Dict[str, List[List[str]]]]] = []

        for s in range(self.pp_degree):
            sched = CycleExactScheduler(self.chip_cfg, self.ddr7_cfg)
            st = _ChipTimelineState(scheduler=sched)
            tmaps_s: List[Dict[str, List[List[str]]]] = []
            tile_seq_offset = 0
            for ll in range(layers_per_stage):
                global_l = s * layers_per_stage + ll
                lyr = ir.layers[global_l]
                tmap = self.layout_pass.apply(
                    lyr,
                    cluster.ddr7_nodes[s],
                    sched.shadow_ddr7,
                    precision=precision,
                    prefix=f"S{s}_L{ll}_",
                    base_tile_seq=tile_seq_offset,
                )
                tiles_count = (
                    (lyr.w_gate.shape[0] // w) * (lyr.w_gate.shape[1] // w) * 2
                    + (lyr.w_down_t.shape[0] // w) * (lyr.w_down_t.shape[1] // w)
                )
                tile_seq_offset += tiles_count + 4
                tmaps_s.append(tmap)
            states.append(st)
            stage_tmaps.append(tmaps_s)

        return states, stage_tmaps

    def _schedule_single_layer_fwd(
        self,
        st: _ChipTimelineState,
        lyr: SwiGLUGraphIR,
        tmap: Dict[str, List[List[str]]],
        batch_rows: int,
        act_bank: str,
        act_slot_prefix: str,
        act_tag_prefix: Optional[str],
        act_ready_cycle: int,
        out_mem1_prefix: str,
        save_gu_prefix: Optional[str] = None,
        save_gu_tag_prefix: Optional[str] = None,
        save_pool_ready_cycle: int = 0,
    ) -> Tuple[int, int, Dict[Tuple[int, int], int]]:
        """
        Schedule one SwiGLU forward layer onto `st.scheduler`.
        Note that DDR7 weight DMA prefetch and MXM weight installation can begin BEFORE `act_ready_cycle`
        (overlapping C2C flight latency with local DDR7 weight prefetch!), while MXM MATVEC waits for `act_ready_cycle`.
        Returns `(first_act_read_or_start, last_act_read_cycle, out_row_ready_map)`.
        """
        w = self.chip_cfg.tile_width
        k_dim, n_dim = lyr.w_gate.shape
        d_dim, _ = lyr.w_down_t.shape
        k_tiles, n_tiles, d_tiles = k_dim // w, n_dim // w, d_dim // w
        ddr7_min_flight = self.ddr7_cfg.t_rcd + self.ddr7_cfg.t_cl + self.ddr7_cfg.t_phy
        ping_pong = ["W_PING", "W_PONG"]

        hidden_ready: Dict[str, int] = {}
        last_input_read_c = act_ready_cycle
        first_compute_c: Optional[int] = None
        out_row_ready: Dict[Tuple[int, int], int] = {}

        tasks = []
        for j in range(n_tiles):
            for i in range(k_tiles):
                emit_g = f"{save_gu_prefix}_G_{j}" if (save_gu_prefix and i == k_tiles - 1) else None
                tag_g = f"{save_gu_tag_prefix}_G_{j}" if (save_gu_tag_prefix and i == k_tiles - 1) else None
                tasks.append(("GATE", tmap["W_gate"][i][j], False, act_bank, f"{act_slot_prefix}_{i}", 0, i == 0, emit_g, tag_g, None))
            for i in range(k_tiles):
                emit_u = f"{save_gu_prefix}_U_{j}" if (save_gu_prefix and i == k_tiles - 1) else None
                tag_u = f"{save_gu_tag_prefix}_U_{j}" if (save_gu_tag_prefix and i == k_tiles - 1) else None
                post_hid = f"HID_{j}" if i == k_tiles - 1 else None
                tasks.append(("UP", tmap["W_up"][i][j], False, act_bank, f"{act_slot_prefix}_{i}", 16, i == 0, emit_u, tag_u, post_hid))
        for m in range(d_tiles):
            for j in range(n_tiles):
                emit_out = f"{out_mem1_prefix}_{m}" if j == n_tiles - 1 else None
                tasks.append(("DOWN", tmap["W_down_t"][m][j], True, "MEM1", f"HID_{j}", 32, j == 0, emit_out, None, None))

        for kind, tid, need_t, a_bank, a_slot, vbase, clr, emit_s, emit_t, post_hid in tasks:
            idx = st.weight_task_idx
            st.weight_task_idx += 1
            sram_slot = ping_pong[idx % 2]
            w_bank = idx % 2

            sram_ready = st.scheduler.schedule_dma_prefetch(
                st.slot_earliest_issue[sram_slot],
                st.slot_min_next_arrival[sram_slot],
                tid,
                sram_slot,
            )
            t_scale = st.scheduler.shadow_ddr7.get_tile_scale(tid)
            iw_earliest = max(sram_ready, st.mxm_bank_free_for_iw[w_bank])
            last_w_read_c, mxm_w_ready_c = st.scheduler.schedule_install_weights(
                iw_earliest, sram_slot, tid, w_bank, transpose_via_sxm=need_t, dequant_scale=t_scale
            )
            st.slot_min_next_arrival[sram_slot] = last_w_read_c + 1
            st.slot_earliest_issue[sram_slot] = max(0, last_w_read_c - ddr7_min_flight)

            if first_compute_c is None:
                first_compute_c = mxm_w_ready_c

            mv_earliest = max(mxm_w_ready_c, st.compute_cursor)
            if kind in ("GATE", "UP"):
                mv_earliest = max(mv_earliest, act_ready_cycle)
                if emit_s is not None:
                    mv_earliest = max(mv_earliest, save_pool_ready_cycle)
                exp_tag = f"{act_tag_prefix}_{a_slot.rsplit('_', 1)[1]}" if act_tag_prefix else None
            else:
                mv_earliest = max(mv_earliest, hidden_ready[a_slot])
                exp_tag = None

            done_c = st.scheduler.schedule_matvec_acc(
                earliest_cycle=mv_earliest,
                act_bank=a_bank,
                act_slot=a_slot,
                batch_rows=batch_rows,
                w_bank=w_bank,
                vreg_base=vbase,
                clear_acc=clr,
                emit_to_mem1_slot=emit_s,
                emit_tag=emit_t,
                expected_act_tag_override=exp_tag,
            )
            if kind in ("GATE", "UP"):
                last_input_read_c = max(last_input_read_c, st.scheduler.last_scheduled_act_read_cycle)

            if kind == "DOWN" and emit_s is not None:
                m_idx = int(emit_s.rsplit("_", 1)[1])
                # Record exact cycle + 1 when each row b of OUT_m landed in MEM1
                for c_chk in range(mv_earliest, done_c + 1):
                    m1_op = st.scheduler.bundles.get(c_chk, {}).get("mem1")
                    if m1_op is not None and m1_op.kind == "WRITE" and m1_op.slot == emit_s:
                        out_row_ready[(m_idx, m1_op.row)] = c_chk + 1

            st.mxm_bank_free_for_iw[w_bank] = mv_earliest + batch_rows + 2
            st.compute_cursor = max(st.compute_cursor, mv_earliest + batch_rows)

            if post_hid is not None:
                silu_done = st.scheduler.schedule_silu_mul_to_mem1(
                    earliest_cycle=done_c,
                    batch_rows=batch_rows,
                    gate_vreg_base=0,
                    up_vreg_base=16,
                    dst_mem1_slot=post_hid,
                )
                hidden_ready[post_hid] = silu_done
                st.compute_cursor = max(st.compute_cursor, silu_done - 1)

        return (first_compute_c or 0), last_input_read_c, out_row_ready

    def _schedule_single_layer_bwd(
        self,
        st: _ChipTimelineState,
        lyr: SwiGLUGraphIR,
        tmap: Dict[str, List[List[str]]],
        batch_rows: int,
        dy_bank: str,
        dy_slot_prefix: str,
        dy_tag_prefix: Optional[str],
        dy_ready_cycle: int,
        saved_gu_prefix: str,
        saved_gu_tag_prefix: str,
        dx_mem1_prefix: str,
    ) -> Tuple[int, int, Dict[Tuple[int, int], int]]:
        """
        Schedule exact analytical SwiGLU backward layer onto `st.scheduler`:
        1) `dH_j = sum_m dY_m @ W_down_t[m][j]` (no transpose!)
        2) `VXM` analytical `dU_j, dG_j` reading tagged `(SAVED_G, SAVED_U)` from `MEM1`
        3) `dX_i = sum_j (dG_j @ W_gate[i][j]^T + dU_j @ W_up[i][j]^T)` (via `SXM` transpose!)
        Returns `(last_dy_read_cycle, last_saved_gu_read_cycle, dx_row_ready_map)`.
        """
        w = self.chip_cfg.tile_width
        k_dim, n_dim = lyr.w_gate.shape
        d_dim, _ = lyr.w_down_t.shape
        k_tiles, n_tiles, d_tiles = k_dim // w, n_dim // w, d_dim // w
        ddr7_min_flight = self.ddr7_cfg.t_rcd + self.ddr7_cfg.t_cl + self.ddr7_cfg.t_phy
        ping_pong = ["W_PING", "W_PONG"]

        last_dy_read_c = dy_ready_cycle
        last_saved_read_c = dy_ready_cycle
        du_dg_ready: Dict[int, int] = {}
        dx_row_ready: Dict[Tuple[int, int], int] = {}

        # Step 1 & 2: For each j in 0..n_tiles-1, compute dH_j and emit (DU_j, DG_j)
        for j in range(n_tiles):
            dh_done = dy_ready_cycle
            for m in range(d_tiles):
                tid = tmap["W_down_t"][m][j]
                idx = st.weight_task_idx
                st.weight_task_idx += 1
                sram_slot = ping_pong[idx % 2]
                w_bank = idx % 2

                sram_ready = st.scheduler.schedule_dma_prefetch(
                    st.slot_earliest_issue[sram_slot],
                    st.slot_min_next_arrival[sram_slot],
                    tid,
                    sram_slot,
                )
                t_scale = st.scheduler.shadow_ddr7.get_tile_scale(tid)
                iw_earliest = max(sram_ready, st.mxm_bank_free_for_iw[w_bank])
                last_w_read_c, mxm_w_ready_c = st.scheduler.schedule_install_weights(
                    iw_earliest, sram_slot, tid, w_bank, transpose_via_sxm=False, dequant_scale=t_scale
                )
                st.slot_min_next_arrival[sram_slot] = last_w_read_c + 1
                st.slot_earliest_issue[sram_slot] = max(0, last_w_read_c - ddr7_min_flight)

                mv_earliest = max(mxm_w_ready_c, st.compute_cursor, dy_ready_cycle)
                exp_tag = f"{dy_tag_prefix}_{m}" if dy_tag_prefix else None
                dh_done = st.scheduler.schedule_matvec_acc(
                    earliest_cycle=mv_earliest,
                    act_bank=dy_bank,
                    act_slot=f"{dy_slot_prefix}_{m}",
                    batch_rows=batch_rows,
                    w_bank=w_bank,
                    vreg_base=0,
                    clear_acc=(m == 0),
                    expected_act_tag_override=exp_tag,
                )
                last_dy_read_c = max(last_dy_read_c, st.scheduler.last_scheduled_act_read_cycle)
                st.mxm_bank_free_for_iw[w_bank] = mv_earliest + batch_rows + 2
                st.compute_cursor = max(st.compute_cursor, mv_earliest + batch_rows)

            saved_r_c, bwd_vxm_done = st.scheduler.schedule_swiglu_bwd_vxm(
                earliest_cycle=max(dh_done, st.compute_cursor),
                batch_rows=batch_rows,
                dh_vreg_base=0,
                g_scratch_vreg_base=16,
                saved_g_mem1_slot=f"{saved_gu_prefix}_G_{j}",
                saved_g_tag=f"{saved_gu_tag_prefix}_G_{j}",
                saved_u_mem1_slot=f"{saved_gu_prefix}_U_{j}",
                saved_u_tag=f"{saved_gu_tag_prefix}_U_{j}",
                dst_du_mem1_slot=f"BWD_DU_{j}",
                dst_dg_mem1_slot=f"BWD_DG_{j}",
            )
            last_saved_read_c = max(last_saved_read_c, saved_r_c)
            du_dg_ready[j] = bwd_vxm_done
            st.compute_cursor = max(st.compute_cursor, bwd_vxm_done - 1)

        # Step 3: For each i in 0..k_tiles-1, accumulate sum_j (dG_j @ W_gate[i][j]^T + dU_j @ W_up[i][j]^T)
        for i in range(k_tiles):
            first_term = True
            for j in range(n_tiles):
                for w_key, grad_slot, is_last in (
                    ("W_gate", f"BWD_DG_{j}", False),
                    ("W_up", f"BWD_DU_{j}", j == n_tiles - 1),
                ):
                    tid = tmap[w_key][i][j]
                    idx = st.weight_task_idx
                    st.weight_task_idx += 1
                    sram_slot = ping_pong[idx % 2]
                    w_bank = idx % 2

                    sram_ready = st.scheduler.schedule_dma_prefetch(
                        st.slot_earliest_issue[sram_slot],
                        st.slot_min_next_arrival[sram_slot],
                        tid,
                        sram_slot,
                    )
                    t_scale = st.scheduler.shadow_ddr7.get_tile_scale(tid)
                    iw_earliest = max(sram_ready, st.mxm_bank_free_for_iw[w_bank])
                    last_w_read_c, mxm_w_ready_c = st.scheduler.schedule_install_weights(
                        iw_earliest, sram_slot, tid, w_bank, transpose_via_sxm=True, dequant_scale=t_scale
                    )
                    st.slot_min_next_arrival[sram_slot] = last_w_read_c + 1
                    st.slot_earliest_issue[sram_slot] = max(0, last_w_read_c - ddr7_min_flight)

                    emit_dx = f"{dx_mem1_prefix}_{i}" if is_last else None
                    mv_earliest = max(mxm_w_ready_c, st.compute_cursor, du_dg_ready[j])
                    dx_done = st.scheduler.schedule_matvec_acc(
                        earliest_cycle=mv_earliest,
                        act_bank="MEM1",
                        act_slot=grad_slot,
                        batch_rows=batch_rows,
                        w_bank=w_bank,
                        vreg_base=32,
                        clear_acc=first_term,
                        emit_to_mem1_slot=emit_dx,
                    )
                    first_term = False
                    st.mxm_bank_free_for_iw[w_bank] = mv_earliest + batch_rows + 2
                    st.compute_cursor = max(st.compute_cursor, mv_earliest + batch_rows)

                    if emit_dx is not None:
                        for c_chk in range(mv_earliest, dx_done + 1):
                            m1_op = st.scheduler.bundles.get(c_chk, {}).get("mem1")
                            if m1_op is not None and m1_op.kind == "WRITE" and m1_op.slot == emit_dx:
                                dx_row_ready[(i, m1_op.row)] = c_chk + 1

        return last_dy_read_c, last_saved_read_c, dx_row_ready

    def _schedule_p2p_c2c_handoff(
        self,
        src_st: _ChipTimelineState,
        dst_st: _ChipTimelineState,
        dst_rank: int,
        num_tiles: int,
        batch_rows: int,
        row_ready_map: Dict[Tuple[int, int], int],
        src_mem1_prefix: str,
        dst_bank: str,
        dst_slot_prefix: str,
        dst_tag_prefix: Optional[str],
        dst_buf_free_cycle: int,
    ) -> Tuple[int, int]:
        """
        Schedule zero-FIFO P2P C2C vector handoff `src_rank -> dst_rank` as each output row `(t_idx, b)` finishes!
        Returns `(last_tx_cycle, all_rows_ready_on_dst_cycle)`.
        """
        flit = max(1, getattr(self.c2c_cfg, "flit_cycles", 1))
        hop = self.c2c_cfg.hop_latency + flit - 1  # == hop_latency when flit_cycles == 1 (legacy)
        src_rank = next(i for i, s in enumerate(self._states_ref) if s is src_st) if flit > 1 else -1
        link_busy = self._link_busy.setdefault((src_rank, dst_rank), set()) if flit > 1 else None
        dst_slot_key = dst_bank.lower()
        last_tx = 0
        max_dst_ready = 0

        for t_idx in range(num_tiles):
            src_slot = f"{src_mem1_prefix}_{t_idx}"
            dst_slot = f"{dst_slot_prefix}_{t_idx}"
            dst_tag = f"{dst_tag_prefix}_{t_idx}" if dst_tag_prefix else None
            for b in range(batch_rows):
                c_tx = max(row_ready_map[(t_idx, b)], dst_buf_free_cycle - hop)
                while True:
                    if link_busy is not None:
                        clash = next((c for c in range(c_tx, c_tx + flit) if c in link_busy), None)
                        if clash is not None:
                            c_tx = clash + 1
                            continue
                    c_rx = c_tx + hop
                    # Avoid C2C port collisions and same-cell SRAM write collisions on both endpoints
                    src_m1 = src_st.scheduler.bundles.get(c_tx, {}).get("mem1")
                    src_ok = src_st.scheduler.slot_free(c_tx, "c2c") and not (
                        src_m1 is not None and src_m1.kind == "WRITE" and src_m1.slot == src_slot and src_m1.row == b
                    )
                    dst_mem = dst_st.scheduler.bundles.get(c_rx, {}).get(dst_slot_key)
                    dst_ok = dst_st.scheduler.slot_free(c_rx, "c2c") and not (
                        dst_mem is not None and dst_mem.slot == dst_slot and dst_mem.row == b
                    )
                    if src_ok and dst_ok:
                        src_st.scheduler.set_slot(
                            c_tx,
                            "c2c",
                            C2COp(kind="SEND", slot=src_slot, row=b, bank="MEM1", dst_rank=dst_rank),
                        )
                        dst_st.scheduler.set_slot(
                            c_rx,
                            "c2c",
                            C2COp(kind="RECV_WRITE", slot=dst_slot, row=b, bank=dst_bank, tag=dst_tag),
                        )
                        if link_busy is not None:
                            link_busy.update(range(c_tx, c_tx + flit))
                        last_tx = max(last_tx, c_tx)
                        max_dst_ready = max(max_dst_ready, c_rx + 1)
                        break
                    c_tx += 1

        return last_tx, max_dst_ready

    def compile_and_prepare(
        self,
        ir: MultiLayerSwiGLUIR,
        cluster: LPUClusterSimulator,
        schedule_mode: str = "inference_microbatch",
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> Tuple[List[List[VLIWBundle]], Dict[str, object]]:
        """
        Compile a multi-layer SwiGLU model across `pp_degree` lockstep chips and pre-allocate initial SRAM buffers.
        `schedule_mode` in `{"inference_microbatch", "1f1b", "gpipe"}`.
        """
        if schedule_mode not in ("inference_microbatch", "1f1b", "gpipe"):
            raise ValueError(f"Unsupported pipeline schedule_mode: {schedule_mode}")

        p = self.pp_degree
        m_count = len(ir.microbatches)
        w = self.chip_cfg.tile_width
        batch_rows, d_dim = ir.microbatches[0].shape
        d_tiles = d_dim // w
        n_tiles = ir.layers[0].w_gate.shape[1] // w
        num_layers = len(ir.layers)
        layers_per_stage = num_layers // p

        states, stage_tmaps = self._init_states_and_map_weights(ir, cluster, precision=precision)
        self._states_ref = states                      # rank lookup for per-directed-link serialization
        self._link_busy: Dict[Tuple[int, int], Set[int]] = {}

        # Allocate SRAM Ping-Pong weights + Stage 0 micro-batch inputs (+ Stage P-1 grad_outputs if Bwd enabled)
        for s in range(p):
            chip = cluster.chips[s]
            chip.allocate_sram_slot("MEM0", "W_PING")
            chip.allocate_sram_slot("MEM0", "W_PONG")
            for j in range(n_tiles):
                chip.allocate_sram_slot("MEM1", f"HID_{j}")

        for mb_idx, x_mb in enumerate(ir.microbatches):
            x_pad = np.zeros((w, d_dim), dtype=np.float64)
            x_pad[:batch_rows, :] = x_mb
            for i in range(d_tiles):
                sname = f"X_IN_MB{mb_idx}_{i}"
                cluster.chips[0].allocate_sram_slot("MEM0", sname, init_data=x_pad[:, i * w : (i + 1) * w], tag=sname)
                cluster.chips[p - 1].allocate_sram_slot("MEM1", f"FINAL_OUT_MB{mb_idx}_{i}")

        is_train = schedule_mode in ("1f1b", "gpipe")
        if is_train:
            if ir.grad_outputs is None:
                raise ValueError(f"{schedule_mode} requires MultiLayerSwiGLUIR.grad_outputs")
            for mb_idx, dy_mb in enumerate(ir.grad_outputs):
                dy_pad = np.zeros((w, d_dim), dtype=np.float64)
                dy_pad[:batch_rows, :] = dy_mb
                for i in range(d_tiles):
                    sname = f"DY_IN_MB{mb_idx}_{i}"
                    cluster.chips[p - 1].allocate_sram_slot(
                        "MEM0", sname, init_data=dy_pad[:, i * w : (i + 1) * w], tag=sname
                    )
                    cluster.chips[0].allocate_sram_slot("MEM1", f"FINAL_DX_MB{mb_idx}_{i}")

        # Build per-stage deterministic local task order (`("F", mb)` and optional `("B", mb)`)
        stage_queues: List[List[Tuple[str, int]]] = []
        per_stage_pool_sizes: List[int] = []
        for s in range(p):
            if not is_train:
                stage_queues.append([("F", mb) for mb in range(m_count)])
                per_stage_pool_sizes.append(0)
            elif schedule_mode == "gpipe":
                stage_queues.append([("F", mb) for mb in range(m_count)] + [("B", mb) for mb in range(m_count)])
                per_stage_pool_sizes.append(m_count)
            else:
                # Megatron-LM 1F1B schedule: Warmup `min(M, P - s)` Fwds -> Steady-state `(1B, 1F)` -> Cooldown Bwds
                pool_sz = min(m_count, p - s)
                per_stage_pool_sizes.append(pool_sz)
                q: List[Tuple[str, int]] = []
                for mb in range(pool_sz):
                    q.append(("F", mb))
                steady_pairs = m_count - pool_sz
                for k in range(steady_pairs):
                    q.append(("B", k))
                    q.append(("F", pool_sz + k))
                for k in range(steady_pairs, m_count):
                    q.append(("B", k))
                stage_queues.append(q)

        # Topological event-driven compilation across all `P` stages
        q_NotDone = [0] * p
        fwd_arrived_cycle: Dict[Tuple[int, int], int] = {(0, mb): 0 for mb in range(m_count)}
        bwd_arrived_cycle: Dict[Tuple[int, int], int] = {(p - 1, mb): 0 for mb in range(m_count)}
        x_pp_buf_free: Dict[Tuple[int, int], int] = {}
        dy_pp_buf_free: Dict[Tuple[int, int], int] = {}
        out_pp_buf_free: Dict[Tuple[int, int], int] = {}
        dx_pp_buf_free: Dict[Tuple[int, int], int] = {}
        saved_pool_free: Dict[Tuple[int, int], int] = {}
        mb_done_cycles: List[int] = [0] * m_count
        stage_active_compute_cycles: List[int] = [0] * p

        total_tasks = sum(len(q) for q in stage_queues)
        completed_tasks = 0

        while completed_tasks < total_tasks:
            progressed = False
            for s in range(p):
                idx_s = q_NotDone[s]
                if idx_s >= len(stage_queues[s]):
                    continue
                op_kind, mb = stage_queues[s][idx_s]
                if op_kind == "F" and (s, mb) not in fwd_arrived_cycle:
                    continue
                if op_kind == "B" and (s, mb) not in bwd_arrived_cycle:
                    continue

                st = states[s]
                buf_parity = mb % 2

                if op_kind == "F":
                    in_ready = fwd_arrived_cycle[(s, mb)]
                    pool_sz = per_stage_pool_sizes[s]
                    pool_idx = (mb % pool_sz) if is_train else 0
                    pool_ready = saved_pool_free.get((s, pool_idx), 0) if is_train else 0

                    c_before = st.compute_cursor
                    cur_act_bank = "MEM0"
                    cur_act_prefix = f"X_IN_MB{mb}" if s == 0 else f"X_PP{buf_parity}"
                    cur_tag_prefix = cur_act_prefix
                    cur_ready = in_ready
                    first_layer_last_read = in_ready
                    last_out_ready_map: Dict[Tuple[int, int], int] = {}

                    for ll in range(layers_per_stage):
                        global_l = s * layers_per_stage + ll
                        is_final_stage_layer = (s == p - 1) and (ll == layers_per_stage - 1)
                        if is_final_stage_layer:
                            out_pref = f"FINAL_OUT_MB{mb}"
                        elif ll == layers_per_stage - 1:
                            out_pref = f"STAGE_OUT_PP{buf_parity}"
                            cur_ready = max(cur_ready, out_pp_buf_free.get((s, buf_parity), 0) - 20)
                        else:
                            out_pref = f"INTER_L{ll}_PP{buf_parity}"

                        save_pref = f"SAVED_L{ll}_P{pool_idx}" if is_train else None
                        save_tag = f"MB{mb}_L{ll}" if is_train else None

                        _, last_in_r, out_map = self._schedule_single_layer_fwd(
                            st=st,
                            lyr=ir.layers[global_l],
                            tmap=stage_tmaps[s][ll],
                            batch_rows=batch_rows,
                            act_bank=cur_act_bank,
                            act_slot_prefix=cur_act_prefix,
                            act_tag_prefix=cur_tag_prefix,
                            act_ready_cycle=cur_ready,
                            out_mem1_prefix=out_pref,
                            save_gu_prefix=save_pref,
                            save_gu_tag_prefix=save_tag,
                            save_pool_ready_cycle=pool_ready,
                        )
                        if ll == 0:
                            first_layer_last_read = last_in_r
                        cur_act_bank = "MEM1"
                        cur_act_prefix = out_pref
                        cur_tag_prefix = None
                        cur_ready = max(out_map.values())
                        last_out_ready_map = out_map

                    stage_active_compute_cycles[s] += max(0, st.compute_cursor - c_before)
                    if s > 0:
                        x_pp_buf_free[(s, buf_parity)] = first_layer_last_read + 1

                    if s < p - 1:
                        last_tx_c, dst_ready_c = self._schedule_p2p_c2c_handoff(
                            src_st=st,
                            dst_st=states[s + 1],
                            dst_rank=s + 1,
                            num_tiles=d_tiles,
                            batch_rows=batch_rows,
                            row_ready_map=last_out_ready_map,
                            src_mem1_prefix=f"STAGE_OUT_PP{buf_parity}",
                            dst_bank="MEM0",
                            dst_slot_prefix=f"X_PP{buf_parity}",
                            dst_tag_prefix=f"X_PP{buf_parity}",
                            dst_buf_free_cycle=x_pp_buf_free.get((s + 1, buf_parity), 0),
                        )
                        out_pp_buf_free[(s, buf_parity)] = last_tx_c + 1
                        fwd_arrived_cycle[(s + 1, mb)] = dst_ready_c
                    else:
                        mb_done_cycles[mb] = max(last_out_ready_map.values())

                else:
                    # Backward task `("B", mb)` on Stage `s`
                    dy_ready = bwd_arrived_cycle[(s, mb)]
                    pool_sz = per_stage_pool_sizes[s]
                    pool_idx = mb % pool_sz
                    c_before = st.compute_cursor

                    cur_dy_bank = "MEM0"
                    cur_dy_prefix = f"DY_IN_MB{mb}" if s == p - 1 else f"DY_PP{buf_parity}"
                    cur_dy_tag = cur_dy_prefix
                    cur_ready = dy_ready
                    top_layer_last_dy_read = dy_ready
                    max_saved_gu_read = dy_ready
                    last_dx_map: Dict[Tuple[int, int], int] = {}

                    for ll in range(layers_per_stage - 1, -1, -1):
                        global_l = s * layers_per_stage + ll
                        if s == 0 and ll == 0:
                            dx_pref = f"FINAL_DX_MB{mb}"
                        elif ll == 0:
                            dx_pref = f"STAGE_DX_PP{buf_parity}"
                            cur_ready = max(cur_ready, dx_pp_buf_free.get((s, buf_parity), 0) - 20)
                        else:
                            dx_pref = f"INTER_DX_L{ll}_PP{buf_parity}"

                        last_dy_r, last_sv_r, dx_map = self._schedule_single_layer_bwd(
                            st=st,
                            lyr=ir.layers[global_l],
                            tmap=stage_tmaps[s][ll],
                            batch_rows=batch_rows,
                            dy_bank=cur_dy_bank,
                            dy_slot_prefix=cur_dy_prefix,
                            dy_tag_prefix=cur_dy_tag,
                            dy_ready_cycle=cur_ready,
                            saved_gu_prefix=f"SAVED_L{ll}_P{pool_idx}",
                            saved_gu_tag_prefix=f"MB{mb}_L{ll}",
                            dx_mem1_prefix=dx_pref,
                        )
                        if ll == layers_per_stage - 1:
                            top_layer_last_dy_read = last_dy_r
                        max_saved_gu_read = max(max_saved_gu_read, last_sv_r)
                        cur_dy_bank = "MEM1"
                        cur_dy_prefix = dx_pref
                        cur_dy_tag = None
                        cur_ready = max(dx_map.values())
                        last_dx_map = dx_map

                    stage_active_compute_cycles[s] += max(0, st.compute_cursor - c_before)
                    saved_pool_free[(s, pool_idx)] = max_saved_gu_read + 1
                    if s < p - 1:
                        dy_pp_buf_free[(s, buf_parity)] = top_layer_last_dy_read + 1

                    if s > 0:
                        last_tx_c, dst_ready_c = self._schedule_p2p_c2c_handoff(
                            src_st=st,
                            dst_st=states[s - 1],
                            dst_rank=s - 1,
                            num_tiles=d_tiles,
                            batch_rows=batch_rows,
                            row_ready_map=last_dx_map,
                            src_mem1_prefix=f"STAGE_DX_PP{buf_parity}",
                            dst_bank="MEM0",
                            dst_slot_prefix=f"DY_PP{buf_parity}",
                            dst_tag_prefix=f"DY_PP{buf_parity}",
                            dst_buf_free_cycle=dy_pp_buf_free.get((s - 1, buf_parity), 0),
                        )
                        dx_pp_buf_free[(s, buf_parity)] = last_tx_c + 1
                        bwd_arrived_cycle[(s - 1, mb)] = dst_ready_c

                q_NotDone[s] += 1
                completed_tasks += 1
                progressed = True

            if not progressed:
                raise RuntimeError("Pipeline DAG compiler encountered an unexpected dependency stall")

        raw_programs = [st.scheduler.pack_bundles() for st in states]
        total_cycles = max(len(prog) for prog in raw_programs)

        # Compute exact on-chip saved activation SRAM slot counts (`2 * n_tiles * layers_per_stage * pool_size`)
        per_stage_saved_sram_slots = [
            2 * n_tiles * layers_per_stage * per_stage_pool_sizes[s] for s in range(p)
        ]
        theoretical_bubble_ratio = (p - 1) / (m_count + p - 1) if p > 1 else 0.0

        info: Dict[str, object] = {
            "pp_degree": p,
            "num_layers": num_layers,
            "num_microbatches": m_count,
            "schedule_mode": schedule_mode,
            "total_cycles": total_cycles,
            "first_microbatch_latency_cycles": mb_done_cycles[0],
            "microbatch_completion_cycles": mb_done_cycles,
            "per_stage_pool_depths": per_stage_pool_sizes,
            "stage0_saved_sram_slots": per_stage_saved_sram_slots[0],
            "cluster_saved_sram_slots": sum(per_stage_saved_sram_slots),
            "theoretical_bubble_ratio": theoretical_bubble_ratio,
        }
        return raw_programs, info


class MultiLayerTensorParallelCompiler:
    """
    Compiles a chained `L`-layer SwiGLU stack across `tp_degree` chips over `M` micro-batches using
    Column/Row sharding + Overlapped C2C Ring All-Reduce per layer, used for exact apples-to-apples
    `TP` vs `PP` throughput-latency frontier comparison on identical multi-layer models & chip counts.
    """

    def __init__(
        self,
        tp_degree: int,
        ddr7_cfg: Optional[DDR7Config] = None,
        chip_cfg: Optional[ChipConfig] = None,
        c2c_cfg: Optional[C2CConfig] = None,
    ):
        self.tp_degree = tp_degree
        self.chip_cfg = chip_cfg or ChipConfig()
        self.ddr7_cfg = ddr7_cfg or DDR7Config()
        self.c2c_cfg = c2c_cfg or C2CConfig()
        self.layout_pass = DDR7LayoutPass(self.chip_cfg, self.ddr7_cfg)

    def compile_and_prepare(
        self,
        ir: MultiLayerSwiGLUIR,
        cluster: LPUClusterSimulator,
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> Tuple[List[List[VLIWBundle]], Dict[str, object]]:
        tp = self.tp_degree
        w = self.chip_cfg.tile_width
        m_count = len(ir.microbatches)
        batch_rows, d_dim = ir.microbatches[0].shape
        d_tiles = d_dim // w
        n_full = ir.layers[0].w_gate.shape[1]
        n_per_rank = n_full // tp
        n_local_tiles = n_per_rank // w
        flit = max(1, getattr(self.c2c_cfg, "flit_cycles", 1))
        hop = self.c2c_cfg.hop_latency + flit - 1  # == hop_latency when flit_cycles == 1 (legacy)
        link_busy: Set[int] = set()  # r -> r+1 serialization windows (symmetric across ranks)

        # Map sharded weights of ALL `L` layers onto each rank's DDR7 & shadow DDR7
        states: List[_ChipTimelineState] = []
        rank_layer_tmaps: List[List[Dict[str, List[List[str]]]]] = [[] for _ in range(tp)]
        rank_layer_irs: List[List[SwiGLUGraphIR]] = [[] for _ in range(tp)]

        for r in range(tp):
            sched = CycleExactScheduler(self.chip_cfg, self.ddr7_cfg)
            states.append(_ChipTimelineState(scheduler=sched))
            chip = cluster.chips[r]
            chip.allocate_sram_slot("MEM0", "W_PING")
            chip.allocate_sram_slot("MEM0", "W_PONG")
            for j in range(n_local_tiles):
                chip.allocate_sram_slot("MEM1", f"HID_{j}")

            n_lo, n_hi = r * n_per_rank, (r + 1) * n_per_rank
            tile_seq_offset = 0
            for l_idx, lyr in enumerate(ir.layers):
                sub_ir = SwiGLUGraphIR(
                    x=ir.microbatches[0],
                    w_gate=lyr.w_gate[:, n_lo:n_hi].copy(),
                    w_up=lyr.w_up[:, n_lo:n_hi].copy(),
                    w_down_t=lyr.w_down_t[:, n_lo:n_hi].copy(),
                )
                tmap = self.layout_pass.apply(
                    sub_ir,
                    cluster.ddr7_nodes[r],
                    sched.shadow_ddr7,
                    precision=precision,
                    prefix=f"R{r}_L{l_idx}_",
                    base_tile_seq=tile_seq_offset,
                )
                tile_seq_offset += (d_tiles * n_local_tiles * 3) + 4
                rank_layer_irs[r].append(sub_ir)
                rank_layer_tmaps[r].append(tmap)

            for mb_idx, x_mb in enumerate(ir.microbatches):
                x_pad = np.zeros((w, d_dim), dtype=np.float64)
                x_pad[:batch_rows, :] = x_mb
                for i in range(d_tiles):
                    sname = f"X_IN_MB{mb_idx}_{i}"
                    chip.allocate_sram_slot("MEM0", sname, init_data=x_pad[:, i * w : (i + 1) * w], tag=sname)
                    chip.allocate_sram_slot("MEM1", f"FINAL_OUT_MB{mb_idx}_{i}")

        helper_pp = PipelineParallelCompiler(1, self.ddr7_cfg, self.chip_cfg, self.c2c_cfg)
        c2c_busy: Set[int] = set()
        mb_done_cycles: List[int] = [0] * m_count

        for mb_idx in range(m_count):
            layer_in_ready = 0
            for l_idx in range(len(ir.layers)):
                is_last_layer = l_idx == len(ir.layers) - 1
                out_pref = f"FINAL_OUT_MB{mb_idx}" if is_last_layer else f"TP_ACT_MB{mb_idx}_L{l_idx}"
                in_bank = "MEM0" if l_idx == 0 else "MEM1"
                in_pref = f"X_IN_MB{mb_idx}" if l_idx == 0 else f"TP_ACT_MB{mb_idx}_L{l_idx - 1}"
                in_tag = in_pref if l_idx == 0 else None

                out_maps = []
                for r in range(tp):
                    _, _, o_map = helper_pp._schedule_single_layer_fwd(
                        st=states[r],
                        lyr=rank_layer_irs[r][l_idx],
                        tmap=rank_layer_tmaps[r][l_idx],
                        batch_rows=batch_rows,
                        act_bank=in_bank,
                        act_slot_prefix=in_pref,
                        act_tag_prefix=in_tag,
                        act_ready_cycle=layer_in_ready,
                        out_mem1_prefix=out_pref,
                    )
                    out_maps.append(o_map)

                if tp == 1:
                    layer_in_ready = max(out_maps[0].values())
                else:
                    # Schedule lockstep Overlapped C2C Ring All-Reduce on `out_pref` across all `tp` ranks
                    all_reduced_done = 0
                    for m_tile in range(d_tiles):
                        slot_name = f"{out_pref}_{m_tile}"
                        for b in range(batch_rows):
                            t0 = max(out_maps[r][(m_tile, b)] for r in range(tp))
                            while True:
                                if flit > 1:
                                    clash = next(
                                        (
                                            (c, h)
                                            for h in range(tp - 1)
                                            for c in range(t0 + h * hop, t0 + h * hop + flit)
                                            if c in link_busy
                                        ),
                                        None,
                                    )
                                    if clash is not None:
                                        t0 = clash[0] - clash[1] * hop + 1
                                        continue
                                ring_ok = all((t0 + h * hop) not in c2c_busy for h in range(tp))
                                mem1_ok = all(
                                    states[r].scheduler.bundles.get(t0 + h * hop, {}).get("mem1") is None
                                    for h in range(tp)
                                    for r in range(tp)
                                )
                                if ring_ok and mem1_ok:
                                    break
                                t0 += 1

                            for h in range(tp):
                                c2c_busy.add(t0 + h * hop)
                            if flit > 1:
                                for h in range(tp - 1):
                                    link_busy.update(range(t0 + h * hop, t0 + h * hop + flit))
                            for r in range(tp):
                                states[r].scheduler.set_slot(
                                    t0, "c2c", C2COp(kind="SEND", slot=slot_name, row=b, bank="MEM1")
                                )
                                for h in range(1, tp):
                                    fwd = "raw" if h < tp - 1 else "none"
                                    states[r].scheduler.set_slot(
                                        t0 + h * hop,
                                        "c2c",
                                        C2COp(kind="RECV_ACC", slot=slot_name, row=b, bank="MEM1", forward_mode=fwd),
                                    )
                            all_reduced_done = max(all_reduced_done, t0 + (tp - 1) * hop + 1)
                    layer_in_ready = all_reduced_done

            mb_done_cycles[mb_idx] = layer_in_ready

        programs = [st.scheduler.pack_bundles() for st in states]
        total_cycles = max(len(prog) for prog in programs)
        return programs, {
            "tp_degree": tp,
            "num_layers": len(ir.layers),
            "num_microbatches": m_count,
            "total_cycles": total_cycles,
            "first_microbatch_latency_cycles": mb_done_cycles[0],
            "microbatch_completion_cycles": mb_done_cycles,
        }
