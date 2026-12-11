"""Multi-Chip Tensor Parallel (Megatron-style Column/Row Split + Deterministic C2C Ring All-Reduce) Compiler."""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Set, Tuple

from ..config import C2CConfig, ChipConfig, DDR7Config
from ..hardware.cluster import LPUClusterSimulator
from ..isa.bundle import VLIWBundle
from ..isa.instructions import C2COp
from ..quantization import PrecisionMode
from .driver import DeterministicLPUCompiler
from .ir import SwiGLUGraphIR


class TensorParallelSwiGLUCompiler:
    """
    Compiles a full SwiGLUGraphIR across `tp_degree` (`1, 2, 4, 8, ...`) lockstep LPU+DDR7 chips:
    1. Column-Parallel `W_gate` & `W_up` (`[K, N] -> [K, N // TP]` per chip in local DDR7);
    2. Local fused `Hidden_r = SiLU(X @ W_gate_r) * (X @ W_up_r)` (`[B, N // TP]`, zero C2C communication);
    3. Row-Parallel `W_down_t` (`[D, N] -> [D, N // TP]` per chip in local DDR7) producing partial sum `Y_r`;
    4. Lockstep Zero-Barrier C2C Ring All-Reduce (`Y = sum_r Y_r`) supporting three compiler schedules:
       - `ring_stream_overlap` : Tile-overlapped streaming C2C All-Reduce (starts streaming `OUT_m` over C2C
         immediately as `OUT_m` completes local MXM/VXM reduction while `OUT_{m+1..}` are still computing!)
       - `ring_stream_blocking`: Waits until all `OUT_0..M-1` finish local compute before starting C2C Ring
       - `ring_rs_ag`          : 2-Phase Bandwidth-Optimal Ring Reduce-Scatter + All-Gather (`2*(TP-1)/TP` link volume)
    """

    def __init__(
        self,
        tp_degree: int,
        ddr7_cfg: Optional[DDR7Config] = None,
        chip_cfg: Optional[ChipConfig] = None,
        c2c_cfg: Optional[C2CConfig] = None,
    ):
        if tp_degree < 1:
            raise ValueError(f"tp_degree must be >= 1, got {tp_degree}")
        self.tp_degree = tp_degree
        self.chip_cfg = chip_cfg or ChipConfig()
        self.ddr7_cfg = ddr7_cfg or DDR7Config()
        self.c2c_cfg = c2c_cfg or C2CConfig()
        self.rank_compilers: List[DeterministicLPUCompiler] = []

    def shard_and_load_weights(
        self,
        full_ir: SwiGLUGraphIR,
        cluster: LPUClusterSimulator,
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> Tuple[List[SwiGLUGraphIR], List[Dict[str, List[List[str]]]]]:
        w = self.chip_cfg.tile_width
        tp = self.tp_degree
        _, n_dim = full_ir.w_gate.shape

        if (n_dim // w) % tp != 0:
            raise ValueError(f"Intermediate tiles ({n_dim // w}) must be divisible by tp_degree={tp}")

        n_per_rank = n_dim // tp
        rank_irs: List[SwiGLUGraphIR] = []
        rank_tile_maps: List[Dict[str, List[List[str]]]] = []
        self.rank_compilers.clear()

        for r in range(tp):
            n_lo, n_hi = r * n_per_rank, (r + 1) * n_per_rank
            sub_ir = SwiGLUGraphIR(
                x=full_ir.x.copy(),
                w_gate=full_ir.w_gate[:, n_lo:n_hi].copy(),
                w_up=full_ir.w_up[:, n_lo:n_hi].copy(),
                w_down_t=full_ir.w_down_t[:, n_lo:n_hi].copy(),
            )
            local_compiler = DeterministicLPUCompiler(ddr7_cfg=self.ddr7_cfg, chip_cfg=self.chip_cfg)
            tmap = local_compiler.map_weights_to_ddr7(sub_ir, cluster.ddr7_nodes[r], precision=precision)
            self.rank_compilers.append(local_compiler)
            rank_irs.append(sub_ir)
            rank_tile_maps.append(tmap)

        return rank_irs, rank_tile_maps

    def compile(
        self,
        rank_irs: List[SwiGLUGraphIR],
        rank_tile_maps: List[Dict[str, List[List[str]]]],
        opt_level: int = 2,
        allreduce_mode: str = "ring_stream_overlap",
    ) -> Tuple[List[List[VLIWBundle]], Dict[str, int]]:
        """
        Compile local compute + deterministic C2C Ring All-Reduce into per-rank VLIW programs.
        Each rank compiles its own local program so per-tile FP8/INT8 `dequant_scale` immediates
        match that rank's sharded weight statistics while keeping cycle schedules lockstep-identical.
        """
        if allreduce_mode not in ("ring_stream_overlap", "ring_stream_blocking", "ring_rs_ag"):
            raise ValueError(f"Unsupported allreduce_mode: {allreduce_mode}")

        tp = self.tp_degree
        w = self.chip_cfg.tile_width
        ir0 = rank_irs[0]
        batch_rows, _ = ir0.x.shape
        d_dim, _ = ir0.w_down_t.shape
        d_tiles = d_dim // w

        # Compile per-rank local compute programs (homogeneous geometry & cycle schedule, rank-specific dequant scales)
        rank_base_programs: List[List[VLIWBundle]] = [
            self.rank_compilers[r].compile_swiglu(rank_irs[r], rank_tile_maps[r], opt_level=opt_level)
            for r in range(tp)
        ]
        base_program = rank_base_programs[0]
        local_compute_cycles = len(base_program)
        for r in range(1, tp):
            if len(rank_base_programs[r]) != local_compute_cycles:
                raise RuntimeError(
                    f"Lockstep violation across ranks: Rank 0={local_compute_cycles} cycles vs Rank {r}={len(rank_base_programs[r])} cycles"
                )

        if tp == 1:
            return [base_program], {
                "local_compute_cycles": local_compute_cycles,
                "total_cycles": local_compute_cycles,
                "exposed_c2c_cycles": 0,
            }

        # Extract exact MEM1 readiness cycle `c + 1` for each partial output row `(m, b)`
        tile_row_ready: Dict[Tuple[int, int], int] = {}
        for c, bnd in enumerate(base_program):
            if bnd.mem1 is not None and bnd.mem1.kind == "WRITE" and bnd.mem1.slot.startswith("OUT_"):
                m_idx = int(bnd.mem1.slot.split("_")[1])
                tile_row_ready[(m_idx, bnd.mem1.row)] = c + 1

        per_rank_c2c: List[Dict[int, C2COp]] = [{} for _ in range(tp)]
        c2c_busy: Set[int] = set()   # cycles whose C2C VLIW slot is taken (symmetric across ranks)
        link_busy: Set[int] = set()  # cycles the r -> r+1 link is serializing a flit (symmetric across ranks)
        flit = max(1, getattr(self.c2c_cfg, "flit_cycles", 1))
        # Effective SEND->RECV distance; equals hop_latency when flit_cycles == 1 (legacy behaviour).
        hop = self.c2c_cfg.hop_latency + flit - 1

        def place(t_start: int, n_tx: int) -> int:
            """Earliest t0 >= t_start whose `tp` C2C slots (t0 + h*hop) are free and whose `n_tx` link
            serialization windows [t0 + h*hop, t0 + h*hop + flit) do not overlap earlier flits; reserves them."""
            t0 = t_start
            while True:
                if any((t0 + h * hop) in c2c_busy for h in range(tp)):
                    t0 += 1
                    continue
                jump = 0
                if flit > 1:
                    for h in range(n_tx):
                        base = t0 + h * hop
                        for c in range(base, base + flit):
                            if c in link_busy:
                                jump = c - base + 1  # every t0' in (t0, t0+jump) still covers cycle c
                                break
                        if jump:
                            break
                if jump:
                    t0 += jump
                    continue
                for h in range(tp):
                    c2c_busy.add(t0 + h * hop)
                if flit > 1:
                    for h in range(n_tx):
                        link_busy.update(range(t0 + h * hop, t0 + h * hop + flit))
                return t0

        if allreduce_mode in ("ring_stream_overlap", "ring_stream_blocking"):
            for m in range(d_tiles):
                for b in range(batch_rows):
                    ready_c = (
                        tile_row_ready[(m, b)]
                        if allreduce_mode == "ring_stream_overlap"
                        else local_compute_cycles
                    )
                    t0 = place(ready_c, tp - 1)

                    slot_name = f"OUT_{m}"
                    for r in range(tp):
                        per_rank_c2c[r][t0] = C2COp(kind="SEND", slot=slot_name, row=b)
                        for h in range(1, tp):
                            fwd = "raw" if h < tp - 1 else "none"
                            per_rank_c2c[r][t0 + h * hop] = C2COp(
                                kind="RECV_ACC", slot=slot_name, row=b, forward_mode=fwd
                            )
        else:
            # 2-Phase Bandwidth-Optimal Ring Reduce-Scatter + All-Gather (`ring_rs_ag`)
            if d_tiles % tp != 0:
                raise ValueError(f"ring_rs_ag requires d_tiles={d_tiles} divisible by tp_degree={tp}")
            shards_per_rank = d_tiles // tp

            for u in range(shards_per_rank):
                for b in range(batch_rows):
                    group_ready_c = max(
                        tile_row_ready[(k * shards_per_rank + u, b)] for k in range(tp)
                    )
                    # Phase A: Reduce-Scatter
                    t_rs = place(group_ready_c, tp - 1)

                    for r in range(tp):
                        send_m = r * shards_per_rank + u
                        per_rank_c2c[r][t_rs] = C2COp(kind="SEND", slot=f"OUT_{send_m}", row=b)
                        for h in range(1, tp):
                            recv_k = (r - h) % tp
                            recv_m = recv_k * shards_per_rank + u
                            fwd = "accum" if h < tp - 1 else "none"
                            per_rank_c2c[r][t_rs + h * hop] = C2COp(
                                kind="RECV_ACC", slot=f"OUT_{recv_m}", row=b, forward_mode=fwd
                            )

                    rs_done_c = t_rs + (tp - 1) * hop + 1

                    # Phase B: All-Gather
                    t_ag = place(rs_done_c, tp - 1)

                    for r in range(tp):
                        own_k = (r + 1) % tp
                        own_m = own_k * shards_per_rank + u
                        per_rank_c2c[r][t_ag] = C2COp(kind="SEND", slot=f"OUT_{own_m}", row=b)
                        for h in range(1, tp):
                            ag_k = (r + 1 - h) % tp
                            ag_m = ag_k * shards_per_rank + u
                            fwd = "raw" if h < tp - 1 else "none"
                            per_rank_c2c[r][t_ag + h * hop] = C2COp(
                                kind="RECV_WRITE", slot=f"OUT_{ag_m}", row=b, forward_mode=fwd
                            )

        total_cycles = max(local_compute_cycles, max(c2c_busy) + 2)
        programs: List[List[VLIWBundle]] = []
        for r in range(tp):
            rank_prog: List[VLIWBundle] = []
            rank_base = rank_base_programs[r]
            c2c_map = per_rank_c2c[r]
            for c in range(total_cycles):
                base_b = rank_base[c] if c < local_compute_cycles else VLIWBundle()
                c2c_op = c2c_map.get(c)
                if c2c_op is not None:
                    rank_prog.append(dataclasses.replace(base_b, c2c=c2c_op))
                else:
                    rank_prog.append(base_b)
            programs.append(rank_prog)

        return programs, {
            "local_compute_cycles": local_compute_cycles,
            "total_cycles": total_cycles,
            "exposed_c2c_cycles": max(0, total_cycles - local_compute_cycles),
        }
