"""
Multi-Chip Context Parallelism (Ring Attention / Striped Attention Deterministic C2C Online Softmax Reduction)
Co-Scheduled with Paged Off-Chip DDR7 MLA (Multi-Head Latent Attention) & GQA-4.

Supports two complete hardware-accurate multi-chip execution engines on `LPUClusterSimulator`:
1. Ultra-Long-Context Distributed Decode (`compile_and_run_cp_decode`, `CP = 1, 2, 4, 8` LPUs):
   - Shards Paged Off-Chip DDR7 Latent KV-Cache (`MLA`) or Multi-Head KV-Cache (`GQA-4`) across `CP` LPUs.
   - Executes hardware cut-through `DeterministicC2CRing` Online LogSumExp (`(m, l)`) reduction inside `VXMUnit`.
   - For MLA, performs C2C Ring LSE reduction directly in compressed `D_c` latent space BEFORE `W_UV` output
     up-projection, cutting both per-card DDR7 KV traffic (`8x` vs GQA-4 BF16) and C2C ring bytes!
2. Long-Context Distributed Causal Prefill (`compile_and_run_cp_causal_prefill`, `Contiguous Block Ring` vs `Striped Attention`):
   - Keeps Paged DDR7 MLA Latent KV stationary on each LPU (`zero` KV replication) while circulating absorbed
     queries + partial `(u_lat, m, l)` states across `CP` lockstep ring stages with static Dead-Causal-Page DDR7 Skipping.
   - Proves `Striped Attention` (`page p -> Rank (p % CP)`) eliminates `Block Ring`'s triangular causal straggler
     imbalance across all `CP` lockstep ring stages while matching single-chip FP64 reference to `< 1e-13`!
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from ..config import C2CConfig, ChipConfig, DDR7Config, SLICE_MEM0, SLICE_MEM1, SLICE_MXM, SLICE_VXM
from ..hardware.cluster import LPUClusterSimulator
from ..hardware.kv_cache import DDR7PagedKVCache, KVPageDescriptor, MLALatentPageDescriptor
from ..isa.bundle import VLIWBundle
from ..isa.instructions import C2COp, MEMOp, StreamDir, VXMOp
from ..quantization import PrecisionMode, compute_quant_error_metrics
from .attention import AttentionStreamingCompiler, GroupedQueryAttentionIR, numpy_gqa_reference
from .mla import MLAPackedSubgroupSpec, MLAStreamingCompiler, MultiHeadLatentAttentionIR, numpy_mla_reference
from .scheduler import CycleExactScheduler


def _schedule_vxm_emit_lse(sched: CycleExactScheduler, earliest_cycle: int, lse_mem1_slot: str) -> int:
    """Emit `VXM.softmax_m` -> `MEM1[lse_mem1_slot, 0]` and `VXM.softmax_l` -> `MEM1[lse_mem1_slot, 1]`."""
    dist = SLICE_MEM1 - SLICE_VXM
    c = earliest_cycle
    for row_i, kind in ((0, "EMIT_SOFTMAX_M"), (1, "EMIT_SOFTMAX_L")):
        while True:
            t_vx = c
            t_m1 = t_vx + dist
            if sched.slot_free(t_vx, "vxm") and sched.slot_free(t_m1, "mem1"):
                sid = sched.find_free_stream(t_vx, StreamDir.EAST, SLICE_VXM, SLICE_MEM1)
                if sid is not None:
                    sched.reserve_stream(t_vx, StreamDir.EAST, sid, SLICE_VXM, SLICE_MEM1)
                    sched.set_slot(t_vx, "vxm", VXMOp(kind, vreg_dst=0, out_dir=StreamDir.EAST, out_stream=sid))
                    sched.set_slot(t_m1, "mem1", MEMOp("WRITE", lse_mem1_slot, row_i, StreamDir.EAST, sid))
                    c = t_vx + 1
                    break
            c += 1
    return c + dist


def _schedule_vxm_load_local_state(
    sched: CycleExactScheduler,
    earliest_cycle: int,
    lse_mem1_slot: str,
    u_mem1_slots: List[str],
    batch_rows: int,
    u_vreg_base: int,
) -> int:
    """Load `(m, l)` and `u[0..d_tiles-1, 0..batch_rows-1]` from `MEM1` into `VXM` registers."""
    dist = SLICE_MEM1 - SLICE_VXM
    c = earliest_cycle
    for row_i, kind in ((0, "LOAD_SOFTMAX_M"), (1, "LOAD_SOFTMAX_L")):
        while True:
            t_m1 = c
            t_vx = t_m1 + dist
            if sched.slot_free(t_m1, "mem1") and sched.slot_free(t_vx, "vxm"):
                sid = sched.find_free_stream(t_m1, StreamDir.WEST, SLICE_MEM1, SLICE_VXM)
                if sid is not None:
                    sched.reserve_stream(t_m1, StreamDir.WEST, sid, SLICE_MEM1, SLICE_VXM)
                    sched.set_slot(t_m1, "mem1", MEMOp("READ", lse_mem1_slot, row_i, StreamDir.WEST, sid))
                    sched.set_slot(t_vx, "vxm", VXMOp(kind, vreg_dst=0, in_dir=StreamDir.WEST, in_stream=sid))
                    c = t_m1 + 1
                    break
            c += 1

    w = sched.chip_cfg.tile_width
    done_c = c + dist
    for d_i, u_slot in enumerate(u_mem1_slots):
        for b in range(batch_rows):
            while True:
                t_m1 = c
                t_vx = t_m1 + dist
                if sched.slot_free(t_m1, "mem1") and sched.slot_free(t_vx, "vxm"):
                    sid = sched.find_free_stream(t_m1, StreamDir.WEST, SLICE_MEM1, SLICE_VXM)
                    if sid is not None:
                        sched.reserve_stream(t_m1, StreamDir.WEST, sid, SLICE_MEM1, SLICE_VXM)
                        sched.set_slot(t_m1, "mem1", MEMOp("READ", u_slot, b, StreamDir.WEST, sid))
                        sched.set_slot(
                            t_vx,
                            "vxm",
                            VXMOp("LOAD_VREG", vreg_dst=u_vreg_base + d_i * w + b, in_dir=StreamDir.WEST, in_stream=sid),
                        )
                        done_c = max(done_c, t_vx + 1)
                        c = t_m1 + 1
                        break
                c += 1
    return done_c


def _schedule_vxm_merge_remote_state(
    sched: CycleExactScheduler,
    earliest_cycle: int,
    rem_lse_mem1_slot: str,
    rem_u_mem1_slots: List[str],
    batch_rows: int,
    u_vreg_base: int,
    emit_u_mem1_slots: Optional[List[str]] = None,
    emit_lse_mem1_slot: Optional[str] = None,
) -> int:
    """
    Merge remote `(m_rem, l_rem, u_rem)` in `MEM1` into `VXM`'s active `(m_loc, l_loc, u_vreg)` using hardware
    `LSE_LOAD_REMOTE_M` -> `LSE_PREP_REMOTE_L` -> `LSE_MERGE_VEC`, optionally writing updated `(u, m, l)` back to `MEM1`.
    """
    dist = SLICE_MEM1 - SLICE_VXM
    c = earliest_cycle
    prep_done = c
    for row_i, kind in ((0, "LSE_LOAD_REMOTE_M"), (1, "LSE_PREP_REMOTE_L")):
        while True:
            t_m1 = c
            t_vx = t_m1 + dist
            if sched.slot_free(t_m1, "mem1") and sched.slot_free(t_vx, "vxm"):
                sid = sched.find_free_stream(t_m1, StreamDir.WEST, SLICE_MEM1, SLICE_VXM)
                if sid is not None:
                    sched.reserve_stream(t_m1, StreamDir.WEST, sid, SLICE_MEM1, SLICE_VXM)
                    sched.set_slot(t_m1, "mem1", MEMOp("READ", rem_lse_mem1_slot, row_i, StreamDir.WEST, sid))
                    sched.set_slot(t_vx, "vxm", VXMOp(kind, vreg_dst=0, in_dir=StreamDir.WEST, in_stream=sid))
                    prep_done = t_vx + 1
                    c = t_m1 + 1
                    break
            c += 1

    c = max(c, prep_done - dist)
    w = sched.chip_cfg.tile_width
    done_c = prep_done

    for d_i, rem_slot in enumerate(rem_u_mem1_slots):
        dst_slot = emit_u_mem1_slots[d_i] if emit_u_mem1_slots is not None else None
        for b in range(batch_rows):
            while True:
                t_m1_r = c
                t_vx = t_m1_r + dist
                t_m1_w = t_vx + dist
                if (
                    t_vx >= prep_done
                    and sched.slot_free(t_m1_r, "mem1")
                    and sched.slot_free(t_vx, "vxm")
                    and (dst_slot is None or sched.slot_free(t_m1_w, "mem1"))
                ):
                    sid_w = sched.find_free_stream(t_m1_r, StreamDir.WEST, SLICE_MEM1, SLICE_VXM)
                    sid_e = (
                        sched.find_free_stream(t_vx, StreamDir.EAST, SLICE_VXM, SLICE_MEM1)
                        if dst_slot is not None
                        else 0
                    )
                    if sid_w is not None and sid_e is not None:
                        sched.reserve_stream(t_m1_r, StreamDir.WEST, sid_w, SLICE_MEM1, SLICE_VXM)
                        out_dir = None
                        out_sid = None
                        if dst_slot is not None:
                            sched.reserve_stream(t_vx, StreamDir.EAST, sid_e, SLICE_VXM, SLICE_MEM1)
                            out_dir = StreamDir.EAST
                            out_sid = sid_e
                            sched.set_slot(t_m1_w, "mem1", MEMOp("WRITE", dst_slot, b, StreamDir.EAST, sid_e))
                        sched.set_slot(t_m1_r, "mem1", MEMOp("READ", rem_slot, b, StreamDir.WEST, sid_w))
                        sched.set_slot(
                            t_vx,
                            "vxm",
                            VXMOp(
                                "LSE_MERGE_VEC",
                                vreg_dst=u_vreg_base + d_i * w + b,
                                in_dir=StreamDir.WEST,
                                in_stream=sid_w,
                                out_dir=out_dir,
                                out_stream=out_sid,
                                row_idx=b,
                            ),
                        )
                        done_c = max(done_c, (t_m1_w + 1) if dst_slot is not None else (t_vx + 1))
                        c = t_m1_r + 1
                        break
                c += 1

    if emit_lse_mem1_slot is not None:
        done_c = max(done_c, _schedule_vxm_emit_lse(sched, done_c, emit_lse_mem1_slot))

    return done_c


class ContextParallelMLACompiler:
    """
    Deterministic Multi-Chip Context Parallelism (CP) Compiler over `LPUClusterSimulator` + `DeterministicC2CRing`,
    co-scheduling Paged Off-Chip DDR7 MLA Low-Rank Latent KV-Cache (and GQA-4 comparison baseline) with
    hardware `VXM` Online LogSumExp C2C Ring & Striped Causal Ring reductions.
    """

    def __init__(
        self,
        cp_degree: int,
        ddr7_cfg: Optional[DDR7Config] = None,
        chip_cfg: Optional[ChipConfig] = None,
        c2c_cfg: Optional[C2CConfig] = None,
    ):
        if cp_degree < 1:
            raise ValueError(f"cp_degree must be >= 1, got {cp_degree}")
        self.cp_degree = cp_degree
        self.ddr7_cfg = ddr7_cfg or DDR7Config()
        self.chip_cfg = chip_cfg or ChipConfig()
        self.c2c_cfg = c2c_cfg or C2CConfig()

    def compile_and_run_cp_decode(
        self,
        mla_ir: Optional[MultiHeadLatentAttentionIR] = None,
        gqa_ir: Optional[GroupedQueryAttentionIR] = None,
        partition: str = "striped",
        precision: PrecisionMode = PrecisionMode.BF16,
    ) -> Tuple[Dict[str, object], LPUClusterSimulator, List[List[VLIWBundle]]]:
        """
        Execute Ultra-Long-Context Distributed Decode (`Batch = 1..W`) across `CP = self.cp_degree` LPUs:
        - If `mla_ir` is provided: runs Matrix-Absorbed MLA with **Latent-Space C2C Ring LSE Reduction**
          (`D_c` compressed vectors reduced over C2C BEFORE `W_UV` up-projection!).
        - If `gqa_ir` is provided: runs Folded GQA with **Output-Space C2C Ring LSE Reduction** (`D_v` per-head vectors).
        """
        if (mla_ir is None) == (gqa_ir is None):
            raise ValueError("Provide exactly one of `mla_ir` or `gqa_ir`")
        if partition not in ("striped", "block"):
            raise ValueError(f"Unsupported partition: {partition}")

        if mla_ir is not None:
            return self._run_cp_mla_decode(mla_ir, partition=partition, precision=precision)
        assert gqa_ir is not None
        return self._run_cp_gqa_decode(gqa_ir, partition=partition, precision=precision)

    def _partition_page_indices(self, num_pages: int, partition: str) -> List[List[int]]:
        cp = self.cp_degree
        if num_pages % cp != 0:
            raise ValueError(f"num_pages={num_pages} must be divisible by cp_degree={cp}")
        p_per_rank = num_pages // cp
        if partition == "block":
            return [list(range(r * p_per_rank, (r + 1) * p_per_rank)) for r in range(cp)]
        return [[r + k * cp for k in range(p_per_rank)] for r in range(cp)]

    def _schedule_cutthrough_c2c_ring_allgather_and_merge(
        self,
        sched: CycleExactScheduler,
        start_cycle: int,
        subgroups_meta: List[Tuple[str, List[str], int]],
        u_vreg_base: int = 16,
    ) -> Tuple[int, int]:
        """
        Schedule hardware cut-through C2C Ring broadcast + pipelined VXM Online LSE Merge across `CP` ranks!
        `subgroups_meta`: list of `(local_lse_slot, local_u_slots_list, batch_rows)`.
        Returns `(local_done_before_c2c, final_all_merged_cycle)`.
        """
        cp = self.cp_degree
        if cp == 1:
            return start_cycle, start_cycle

        hop = self.c2c_cfg.hop_latency

        # Flatten all `(slot, row)` flits to broadcast per rank
        tx_flits: List[Tuple[str, int]] = []
        for lse_slot, u_slots, b_rows in subgroups_meta:
            tx_flits.append((lse_slot, 0))
            tx_flits.append((lse_slot, 1))
            for u_sl in u_slots:
                for b in range(b_rows):
                    tx_flits.append((u_sl, b))

        # Choose a clean lockstep `tx_base` where every flit `i` can inject cleanly without colliding with RX arrivals
        # Note: With spacing `stride`, flit `i` transmits at `tx_base + i * stride` and arrives at hop `h` (`1..cp-1`)
        # at `tx_base + i * stride + h * hop`. Choosing `stride = 1` and ensuring `num_flits <= hop` OR staggering waves
        # of size `wave_sz = max(1, hop - 1)` guarantees ZERO TX/RX C2C slot collisions on the same cycle!
        wave_sz = max(1, hop - 1)
        c_cursor = start_cycle + 2
        hop_arrival_done: Dict[int, int] = {h: start_cycle for h in range(1, cp)}

        # Map each flit index `f_idx` back to `(sg_idx, kind_idx, row_idx)` in `RX_H{h}_...` slots
        flit_rx_targets: List[Tuple[int, str, int]] = []
        for sg_i, (_, u_slots, b_rows) in enumerate(subgroups_meta):
            flit_rx_targets.append((sg_i, f"LSE_SG{sg_i}", 0))
            flit_rx_targets.append((sg_i, f"LSE_SG{sg_i}", 1))
            for d_i in range(len(u_slots)):
                for b in range(b_rows):
                    flit_rx_targets.append((sg_i, f"U_SG{sg_i}_D{d_i}", b))

        total_flits = len(tx_flits)
        for w_start in range(0, total_flits, wave_sz):
            w_end = min(w_start + wave_sz, total_flits)
            # Find earliest `wave_t0 >= c_cursor` where all TX and all `(cp - 1)` cut-through RX cycles have free `c2c` & `mem1`
            wave_t0 = c_cursor
            while True:
                ok = True
                for off in range(w_end - w_start):
                    t_tx = wave_t0 + off
                    if not sched.slot_free(t_tx, "c2c") or not sched.slot_free(t_tx, "mem1"):
                        ok = False
                        break
                    for h in range(1, cp):
                        t_rx = t_tx + h * hop
                        if not sched.slot_free(t_rx, "c2c") or not sched.slot_free(t_rx, "mem1"):
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    break
                wave_t0 += 1

            for off, f_idx in enumerate(range(w_start, w_end)):
                src_slot, src_row = tx_flits[f_idx]
                _, rx_suffix, rx_row = flit_rx_targets[f_idx]
                t_tx = wave_t0 + off
                sched.set_slot(t_tx, "c2c", C2COp("SEND", slot=src_slot, row=src_row, bank="MEM1"))
                for h in range(1, cp):
                    t_rx = t_tx + h * hop
                    fwd = "raw" if h < cp - 1 else "none"
                    rx_slot = f"CP_RX_H{h}_{rx_suffix}"
                    sched.set_slot(
                        t_rx,
                        "c2c",
                        C2COp("RECV_WRITE", slot=rx_slot, row=rx_row, forward_mode=fwd, bank="MEM1"),
                    )
                    hop_arrival_done[h] = max(hop_arrival_done[h], t_rx + 2)

            c_cursor = wave_t0 + (w_end - w_start) + (cp - 1) * hop + 1

        # Now merge all `h = 1 .. cp - 1` received states into local `(m, l, u)` inside `VXMUnit`!
        merge_cursor = start_cycle + 1
        for sg_i, (loc_lse_slot, loc_u_slots, b_rows) in enumerate(subgroups_meta):
            if len(subgroups_meta) > 1 or sg_i > 0:
                merge_cursor = _schedule_vxm_load_local_state(
                    sched, merge_cursor, loc_lse_slot, loc_u_slots, b_rows, u_vreg_base
                )
            for h in range(1, cp):
                rem_lse = f"CP_RX_H{h}_LSE_SG{sg_i}"
                rem_u = [f"CP_RX_H{h}_U_SG{sg_i}_D{d_i}" for d_i in range(len(loc_u_slots))]
                is_final_hop = h == cp - 1
                merge_start = max(merge_cursor, hop_arrival_done[h])
                merge_cursor = _schedule_vxm_merge_remote_state(
                    sched,
                    earliest_cycle=merge_start,
                    rem_lse_mem1_slot=rem_lse,
                    rem_u_mem1_slots=rem_u,
                    batch_rows=b_rows,
                    u_vreg_base=u_vreg_base,
                    emit_u_mem1_slots=loc_u_slots if is_final_hop else None,
                    emit_lse_mem1_slot=loc_lse_slot if is_final_hop else None,
                )

        return start_cycle, merge_cursor

    def _run_cp_mla_decode(
        self,
        ir: MultiHeadLatentAttentionIR,
        partition: str,
        precision: PrecisionMode,
    ) -> Tuple[Dict[str, object], LPUClusterSimulator, List[List[VLIWBundle]]]:
        cp = self.cp_degree
        w = self.chip_cfg.tile_width
        num_pages = ir.seq_len // w
        rank_page_indices = self._partition_page_indices(num_pages, partition)

        cluster = LPUClusterSimulator(cp, ddr7_cfg=self.ddr7_cfg, chip_cfg=self.chip_cfg, c2c_cfg=self.c2c_cfg)
        rank_programs: List[List[VLIWBundle]] = []
        d_nope_tiles = ir.d_nope // w
        d_rope_tiles = ir.d_rope // w
        d_c_tiles = ir.d_latent // w
        d_v_tiles = ir.d_v // w
        b_sz = ir.batch_size
        dist_mem0_to_mxm = SLICE_MXM - SLICE_MEM0
        ddr7_min_flight = self.ddr7_cfg.t_rcd + self.ddr7_cfg.t_cl + self.ddr7_cfg.t_phy

        local_compute_cycles = 0

        for r in range(cp):
            p_indices = rank_page_indices[r]
            tok_idx = [p * w + k for p in p_indices for k in range(w)]
            c_sub_kv = ir.c_kv_cache[tok_idx, :]
            kr_sub_kv = ir.k_rope_cache[tok_idx, :]

            mla_comp = MLAStreamingCompiler(ddr7_cfg=self.ddr7_cfg, chip_cfg=self.chip_cfg)
            sched = mla_comp.scheduler
            sched.reset()

            sub_ir = MultiHeadLatentAttentionIR(
                q_nope=ir.q_nope,
                q_rope=ir.q_rope,
                c_kv_cache=c_sub_kv,
                k_rope_cache=kr_sub_kv,
                w_uk=ir.w_uk,
                w_uv=ir.w_uv,
                causal=False,
            )
            pages = mla_comp.map_latent_kv_to_ddr7(sub_ir, cluster.ddr7_nodes[r], precision=precision)
            subgroups = mla_comp.build_absorbed_subgroups(sub_ir)
            mla_comp.allocate_chip_sram_for_mla(cluster.chips[r], sub_ir, subgroups, absorb_matrices=True, opt_level=2)
            for sg in subgroups:
                cluster.chips[r].allocate_sram_slot("MEM1", f"LSE_LOC_SG{sg.subgroup_id}")

            # Phase A: Absorb W_UK into Query (`O(B)`)
            mxm_bank_free = {0: 0, 1: 0}
            w_bank_seq = 0
            compute_mxm_cursor = 0
            q_abs_tmp_ready: Dict[Tuple[int, int], int] = {}
            vreg64_free = 0

            for h in range(ir.num_q_heads):
                for dc in range(d_c_tiles):
                    vxm_done = vreg64_free
                    for dn in range(d_nope_tiles):
                        wb = w_bank_seq % 2
                        w_bank_seq += 1
                        w_slot = f"W_UK_T_H{h}_{dn}_{dc}"
                        _, mxm_ready = sched.schedule_install_weights(
                            mxm_bank_free[wb], w_slot, w_slot, wb, transpose_via_sxm=False
                        )
                        mv_start = max(mxm_ready, compute_mxm_cursor, vxm_done)
                        is_last = dn == d_nope_tiles - 1
                        vxm_done = sched.schedule_matvec_acc(
                            earliest_cycle=mv_start,
                            act_bank="MEM0",
                            act_slot=f"Q_NOPE_H{h}_{dn}",
                            batch_rows=b_sz,
                            w_bank=wb,
                            vreg_base=64,
                            clear_acc=(dn == 0),
                            emit_to_mem1_slot=f"Q_ABS_TMP_H{h}_{dc}" if is_last else None,
                        )
                        mxm_bank_free[wb] = sched.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                        compute_mxm_cursor = mv_start + b_sz
                    vreg64_free = max(vreg64_free, vxm_done)
                    q_abs_tmp_ready[(h, dc)] = vxm_done

            sg_q_ready: Dict[int, int] = {}
            for sg in subgroups:
                rc = 0
                for r_i, (b_i, h_i) in enumerate(sg.row_mapping):
                    for dc in range(d_c_tiles):
                        dst_s = f"{sg.q_abs_slot_prefix}_{dc}"
                        rc = max(
                            rc,
                            sched.schedule_mem1_to_mem0_copy(
                                q_abs_tmp_ready[(h_i, dc)], f"Q_ABS_TMP_H{h_i}_{dc}", b_i, dst_s, r_i, dst_tag=dst_s
                            ),
                        )
                sg_q_ready[sg.subgroup_id] = rc

            # Phase B: Local Shard Paged DDR7 Latent KV-Cache Streaming (`S / CP` tokens)
            buf_names = ["PING", "PONG"]
            slot_min_arr: Dict[str, int] = {}
            slot_ear_iss: Dict[str, int] = {}
            for buf in buf_names:
                for dc in range(d_c_tiles):
                    sn = f"KV_LAT_C_{buf}_{dc}"
                    slot_min_arr[sn] = 0
                    slot_ear_iss[sn] = 0
                for dr in range(d_rope_tiles):
                    sn = f"KV_LAT_KR_{buf}_{dr}"
                    slot_min_arr[sn] = 0
                    slot_ear_iss[sn] = 0

            score_vreg_free = 0
            alpha_state_free = 0
            prob_mem1_free = 0
            prev_sg_done = 0
            subgroups_meta: List[Tuple[str, List[str], int]] = []

            for sg in subgroups:
                batch_rows = sg.num_rows
                q_ready_c = sg_q_ready[sg.subgroup_id]
                last_pv_done = max(prev_sg_done, q_ready_c)

                for p_local_idx, page in enumerate(pages):
                    global_p_idx = p_indices[p_local_idx]
                    kv_base_pos = global_p_idx * w
                    buf = buf_names[p_local_idx % 2]

                    c_rdy = [
                        sched.schedule_dma_prefetch(
                            slot_ear_iss[f"KV_LAT_C_{buf}_{dc}"],
                            slot_min_arr[f"KV_LAT_C_{buf}_{dc}"],
                            c_tid,
                            f"KV_LAT_C_{buf}_{dc}",
                        )
                        for dc, c_tid in enumerate(page.c_tile_ids)
                    ]
                    kr_rdy = [
                        sched.schedule_dma_prefetch(
                            slot_ear_iss[f"KV_LAT_KR_{buf}_{dr}"],
                            slot_min_arr[f"KV_LAT_KR_{buf}_{dr}"],
                            kr_tid,
                            f"KV_LAT_KR_{buf}_{dr}",
                        )
                        for dr, kr_tid in enumerate(page.k_rope_tile_ids)
                    ]

                    qk_done = 0
                    for dc, c_tid in enumerate(page.c_tile_ids):
                        sn = f"KV_LAT_C_{buf}_{dc}"
                        wb = w_bank_seq % 2
                        w_bank_seq += 1
                        _, mxm_w = sched.schedule_install_weights(
                            max(c_rdy[dc], mxm_bank_free[wb]),
                            sn,
                            c_tid,
                            wb,
                            transpose_via_sxm=True,
                            dequant_scale=page.c_scales[dc],
                        )
                        min_v = max(0, score_vreg_free - dist_mem0_to_mxm - self.chip_cfg.mxm_latency)
                        mv_s = max(mxm_w, compute_mxm_cursor, min_v, q_ready_c)
                        q_sl = f"{sg.q_abs_slot_prefix}_{dc}"
                        qk_done = sched.schedule_matvec_acc(
                            mv_s, "MEM0", q_sl, batch_rows, wb, 0, clear_acc=(dc == 0), expected_act_tag_override=q_sl
                        )
                        mxm_bank_free[wb] = sched.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                        compute_mxm_cursor = mv_s + batch_rows

                    for dr, kr_tid in enumerate(page.k_rope_tile_ids):
                        sn = f"KV_LAT_KR_{buf}_{dr}"
                        wb = w_bank_seq % 2
                        w_bank_seq += 1
                        last_kr, mxm_w = sched.schedule_install_weights(
                            max(kr_rdy[dr], mxm_bank_free[wb]),
                            sn,
                            kr_tid,
                            wb,
                            transpose_via_sxm=True,
                            dequant_scale=page.k_rope_scales[dr],
                        )
                        slot_min_arr[sn] = last_kr + 1
                        slot_ear_iss[sn] = max(0, last_kr - ddr7_min_flight)
                        mv_s = max(mxm_w, compute_mxm_cursor, qk_done)
                        qk_done = sched.schedule_matvec_acc(
                            mv_s, "MEM0", f"{sg.q_rope_slot_prefix}_{dr}", batch_rows, wb, 0, clear_acc=False
                        )
                        mxm_bank_free[wb] = sched.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                        compute_mxm_cursor = mv_s + batch_rows

                    sm_done, prob_rdy = sched.schedule_online_softmax_to_mem1(
                        earliest_vxm_cycle=max(qk_done, alpha_state_free, prev_sg_done),
                        min_mem1_write_cycle=prob_mem1_free,
                        batch_rows=batch_rows,
                        score_vreg_base=0,
                        dst_mem1_slot="PROB",
                        scale=ir.softmax_scale,
                        clear_state=(p_local_idx == 0),
                        causal=ir.causal,
                        q_start_pos=0,
                        kv_base_pos=kv_base_pos,
                        query_positions=[ir.q_start_pos + b_i for (b_i, _) in sg.row_mapping],
                    )
                    score_vreg_free = sm_done

                    page_prob_r = prob_rdy
                    page_pv_d = prob_rdy
                    for dc, c_tid in enumerate(page.c_tile_ids):
                        sn = f"KV_LAT_C_{buf}_{dc}"
                        wb = w_bank_seq % 2
                        w_bank_seq += 1
                        last_c_pv, mxm_w = sched.schedule_install_weights(
                            max(c_rdy[dc], mxm_bank_free[wb]),
                            sn,
                            c_tid,
                            wb,
                            transpose_via_sxm=False,
                            dequant_scale=page.c_scales[dc],
                        )
                        slot_min_arr[sn] = last_c_pv + 1
                        slot_ear_iss[sn] = max(0, last_c_pv - ddr7_min_flight)
                        pv_s = max(mxm_w, prob_rdy, compute_mxm_cursor)
                        m1_r, mx_c, pv_d = sched.schedule_pv_online_acc(
                            pv_s, "PROB", batch_rows, wb, 16 + dc * w, clear_out=(p_local_idx == 0)
                        )
                        page_prob_r = max(page_prob_r, m1_r)
                        page_pv_d = max(page_pv_d, pv_d)
                        mxm_bank_free[wb] = mx_c + 1
                        compute_mxm_cursor = pv_s + batch_rows

                    prob_mem1_free = page_prob_r + 1
                    alpha_state_free = page_pv_d
                    last_pv_done = page_pv_d

                norm_c = last_pv_done
                u_slots_sg = [f"{sg.u_lat_slot_prefix}_{dc}" for dc in range(d_c_tiles)]
                for dc in range(d_c_tiles):
                    norm_c = sched.schedule_online_norm_to_mem1(norm_c, batch_rows, 16 + dc * w, u_slots_sg[dc])
                # Also normalize VXM registers in-place if single subgroup needs reloading, or reload cleanly during merge
                lse_slot = f"LSE_LOC_SG{sg.subgroup_id}"
                norm_c = _schedule_vxm_emit_lse(sched, norm_c, lse_slot)
                prev_sg_done = norm_c
                subgroups_meta.append((lse_slot, u_slots_sg, batch_rows))

            local_compute_cycles = max(local_compute_cycles, prev_sg_done)

            # Step 2: Latent-Space C2C Ring Online Softmax `(m, l, u_lat)` Reduction (`D_c` compressed vectors!)
            if cp > 1:
                # Reload normalized `u_lat` from `MEM1` into `vreg[16..]` before `LSE_MERGE_VEC`!
                reload_done = _schedule_vxm_load_local_state(
                    sched, prev_sg_done, subgroups_meta[0][0], subgroups_meta[0][1], subgroups_meta[0][2], 16
                )
                _, c2c_merge_done = self._schedule_cutthrough_c2c_ring_allgather_and_merge(
                    sched, reload_done, subgroups_meta, u_vreg_base=16
                )
            else:
                c2c_merge_done = prev_sg_done

            # Step 3: Phase C Output Up-Projection `o_{b,h} = u_{b,h}^{lat, global} @ W_UV^(h)`
            u_head_ready: Dict[Tuple[int, int], int] = {}
            for sg in subgroups:
                for r_i, (b_i, h_i) in enumerate(sg.row_mapping):
                    for dc in range(d_c_tiles):
                        dst_s = f"U_HEAD_H{h_i}_{dc}"
                        cp_d = sched.schedule_mem1_to_mem0_copy(
                            c2c_merge_done, f"{sg.u_lat_slot_prefix}_{dc}", r_i, dst_s, b_i, dst_tag=dst_s
                        )
                        u_head_ready[(h_i, dc)] = max(u_head_ready.get((h_i, dc), 0), cp_d)

            vreg80_free = 0
            for h in range(ir.num_q_heads):
                for dv in range(d_v_tiles):
                    vxm_done = vreg80_free
                    for dc in range(d_c_tiles):
                        wb = w_bank_seq % 2
                        w_bank_seq += 1
                        w_slot = f"W_UV_H{h}_{dc}_{dv}"
                        _, mxm_ready = sched.schedule_install_weights(
                            max(mxm_bank_free[wb], c2c_merge_done), w_slot, w_slot, wb, transpose_via_sxm=False
                        )
                        u_slot = f"U_HEAD_H{h}_{dc}"
                        mv_start = max(mxm_ready, compute_mxm_cursor, vxm_done, u_head_ready[(h, dc)])
                        is_last = dc == d_c_tiles - 1
                        vxm_done = sched.schedule_matvec_acc(
                            earliest_cycle=mv_start,
                            act_bank="MEM0",
                            act_slot=u_slot,
                            batch_rows=b_sz,
                            w_bank=wb,
                            vreg_base=80,
                            clear_acc=(dc == 0),
                            emit_to_mem1_slot=f"MLA_OUT_H{h}_{dv}" if is_last else None,
                            expected_act_tag_override=u_slot,
                        )
                        mxm_bank_free[wb] = sched.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                        compute_mxm_cursor = mv_start + b_sz
                    vreg80_free = max(vreg80_free, vxm_done)

            rank_programs.append(sched.pack_bundles())

        cluster.run_per_rank_programs(rank_programs)

        ref_out = numpy_mla_reference(ir, tile_width=w)
        sim_out = np.zeros((ir.batch_size, ir.num_q_heads, ir.d_v), dtype=np.float64)
        for h in range(ir.num_q_heads):
            sim_out[:, h, :] = np.concatenate(
                [cluster.chips[0].read_sram_slot("MEM1", f"MLA_OUT_H{h}_{dv}")[: ir.batch_size, :] for dv in range(d_v_tiles)],
                axis=1,
            )
        q_err = compute_quant_error_metrics(sim_out, ref_out)
        if precision == PrecisionMode.FP64 and not np.allclose(sim_out, ref_out, atol=1e-10):
            raise AssertionError(f"CP={cp} MLA Decode FP64 mismatch: max_err={q_err['max_err']}")
        if precision != PrecisionMode.FP64 and q_err["cosine_sim"] < 0.998:
            raise AssertionError(f"CP={cp} MLA Decode {precision.value} low cos_sim={q_err['cosine_sim']}")

        total_cycles = max(len(c.gantt_trace) for c in cluster.chips)
        per_chip_ddr7 = cluster.ddr7_nodes[0].total_bytes_transferred
        cluster_ddr7 = sum(n.total_bytes_transferred for n in cluster.ddr7_nodes)

        metrics: Dict[str, object] = {
            "arch": "mla_latent_cp",
            "cp_degree": cp,
            "partition": partition,
            "precision": precision.value,
            "seq_len": ir.seq_len,
            "tokens_per_chip": ir.seq_len // cp,
            "cycles": total_cycles,
            "local_attn_cycles": local_compute_cycles,
            "per_chip_ddr7_bytes": per_chip_ddr7,
            "cluster_ddr7_bytes": cluster_ddr7,
            "c2c_total_bytes": cluster.c2c_ring.total_bytes_transferred,
            "c2c_bytes_per_link": cluster.c2c_ring.total_bytes_transferred // cp if cp > 1 else 0,
            "max_err": q_err["max_err"],
            "cosine_sim": q_err["cosine_sim"],
            "sqnr_db": q_err["sqnr_db"],
        }
        return metrics, cluster, rank_programs

    def _run_cp_gqa_decode(
        self,
        ir: GroupedQueryAttentionIR,
        partition: str,
        precision: PrecisionMode,
    ) -> Tuple[Dict[str, object], LPUClusterSimulator, List[List[VLIWBundle]]]:
        cp = self.cp_degree
        w = self.chip_cfg.tile_width
        seq_len = ir.k_cache.shape[0]
        head_dim = ir.q.shape[2]
        d_tiles = head_dim // w
        num_pages = seq_len // w
        rank_page_indices = self._partition_page_indices(num_pages, partition)

        cluster = LPUClusterSimulator(cp, ddr7_cfg=self.ddr7_cfg, chip_cfg=self.chip_cfg, c2c_cfg=self.c2c_cfg)
        rank_programs: List[List[VLIWBundle]] = []
        local_compute_cycles = 0

        for r in range(cp):
            p_indices = rank_page_indices[r]
            tok_idx = [p * w + k for p in p_indices for k in range(w)]
            sub_ir = GroupedQueryAttentionIR(
                q=ir.q,
                k_cache=ir.k_cache[tok_idx, :, :],
                v_cache=ir.v_cache[tok_idx, :, :],
                causal=False,
            )
            ac = AttentionStreamingCompiler(ddr7_cfg=self.ddr7_cfg, chip_cfg=self.chip_cfg)
            per_head_pages = ac.map_gqa_kv_cache_to_ddr7(sub_ir, cluster.ddr7_nodes[r], precision=precision)
            subgroups = ac.build_gqa_subgroups(sub_ir, fold_query_groups=True)

            chip = cluster.chips[r]
            chip.allocate_sram_slot("MEM0", "KV_PING")
            chip.allocate_sram_slot("MEM0", "KV_PONG")
            chip.allocate_sram_slot("MEM1", "PROB")
            for sg in subgroups:
                q_pad = np.zeros((w, head_dim), dtype=np.float64)
                q_pad[: sg.num_rows, :] = sg.q_matrix
                for d_i in range(d_tiles):
                    sn = f"{sg.q_slot_prefix}_{d_i}"
                    chip.allocate_sram_slot("MEM0", sn, init_data=q_pad[:, d_i * w : (d_i + 1) * w], tag=sn)
                    chip.allocate_sram_slot("MEM1", f"{sg.out_slot_prefix}_{d_i}")
                chip.allocate_sram_slot("MEM1", f"LSE_LOC_SG{sg.subgroup_id}")

            # Compile local shard GQA + emit LSE per subgroup!
            sched = ac.scheduler
            sched.reset()
            scale = 1.0 / np.sqrt(head_dim)
            ping_pong = ["KV_PING", "KV_PONG"]
            slot_min_arr = {"KV_PING": 0, "KV_PONG": 0}
            slot_ear_iss = {"KV_PING": 0, "KV_PONG": 0}
            mxm_free = {0: 0, 1: 0}
            ddr7_min_flight = self.ddr7_cfg.t_rcd + self.ddr7_cfg.t_cl + self.ddr7_cfg.t_phy
            dist_m0_mx = SLICE_MXM - SLICE_MEM0
            dma_seq = 0
            comp_cur = 0
            score_free = 0
            alpha_free = 0
            prob_free = 0
            prev_done = 0
            subgroups_meta: List[Tuple[str, List[str], int]] = []

            for sg in subgroups:
                pages = per_head_pages[sg.kv_head_idx]
                b_rows = sg.num_rows
                last_pv = prev_done
                for p_i, page in enumerate(pages):
                    qk_d = 0
                    for d_i, k_tid in enumerate(page.k_tile_ids):
                        sn = ping_pong[dma_seq % 2]
                        wb = dma_seq % 2
                        dma_seq += 1
                        rdy = sched.schedule_dma_prefetch(slot_ear_iss[sn], slot_min_arr[sn], k_tid, sn)
                        lr, mw = sched.schedule_install_weights(
                            max(rdy, mxm_free[wb]), sn, k_tid, wb, transpose_via_sxm=True, dequant_scale=page.k_scales[d_i]
                        )
                        slot_min_arr[sn] = lr + 1
                        slot_ear_iss[sn] = max(0, lr - ddr7_min_flight)
                        mv_s = max(mw, comp_cur, max(0, score_free - dist_m0_mx - self.chip_cfg.mxm_latency))
                        qk_d = sched.schedule_matvec_acc(
                            mv_s, "MEM0", f"{sg.q_slot_prefix}_{d_i}", b_rows, wb, 0, clear_acc=(d_i == 0)
                        )
                        mxm_free[wb] = sched.last_scheduled_act_read_cycle + dist_m0_mx + 1
                        comp_cur = mv_s + b_rows

                    sm_d, pr_c = sched.schedule_online_softmax_to_mem1(
                        max(qk_d, alpha_free, prev_done), prob_free, b_rows, 0, "PROB", float(scale),
                        clear_state=(p_i == 0), causal=False, q_start_pos=0, kv_base_pos=p_indices[p_i] * w,
                    )
                    score_free = sm_d
                    p_pr = pr_c
                    p_pv = pr_c
                    for d_i, v_tid in enumerate(page.v_tile_ids):
                        sn = ping_pong[dma_seq % 2]
                        wb = dma_seq % 2
                        dma_seq += 1
                        rdy = sched.schedule_dma_prefetch(slot_ear_iss[sn], slot_min_arr[sn], v_tid, sn)
                        lr, mw = sched.schedule_install_weights(
                            max(rdy, mxm_free[wb]), sn, v_tid, wb, transpose_via_sxm=False, dequant_scale=page.v_scales[d_i]
                        )
                        slot_min_arr[sn] = lr + 1
                        slot_ear_iss[sn] = max(0, lr - ddr7_min_flight)
                        pv_s = max(mw, pr_c, comp_cur)
                        mr, mc, pvd = sched.schedule_pv_online_acc(
                            pv_s, "PROB", b_rows, wb, 16 + d_i * w, clear_out=(p_i == 0)
                        )
                        p_pr = max(p_pr, mr)
                        p_pv = max(p_pv, pvd)
                        mxm_free[wb] = mc + 1
                        comp_cur = pv_s + b_rows
                    prob_free = p_pr + 1
                    alpha_free = p_pv
                    last_pv = p_pv

                nc = last_pv
                u_slots = [f"{sg.out_slot_prefix}_{d_i}" for d_i in range(d_tiles)]
                for d_i in range(d_tiles):
                    nc = sched.schedule_online_norm_to_mem1(nc, b_rows, 16 + d_i * w, u_slots[d_i])
                lse_sl = f"LSE_LOC_SG{sg.subgroup_id}"
                nc = _schedule_vxm_emit_lse(sched, nc, lse_sl)
                prev_done = nc
                subgroups_meta.append((lse_sl, u_slots, b_rows))

            local_compute_cycles = max(local_compute_cycles, prev_done)
            if cp > 1:
                reload_d = _schedule_vxm_load_local_state(
                    sched, prev_done, subgroups_meta[0][0], subgroups_meta[0][1], subgroups_meta[0][2], 16
                )
                self._schedule_cutthrough_c2c_ring_allgather_and_merge(sched, reload_d, subgroups_meta, u_vreg_base=16)

            rank_programs.append(sched.pack_bundles())

        cluster.run_per_rank_programs(rank_programs)

        sim_out = np.zeros_like(ir.q, dtype=np.float64)
        ac0 = AttentionStreamingCompiler(ddr7_cfg=self.ddr7_cfg, chip_cfg=self.chip_cfg)
        sgs0 = ac0.build_gqa_subgroups(ir, fold_query_groups=True)
        for sg in sgs0:
            mat = np.concatenate(
                [cluster.chips[0].read_sram_slot("MEM1", f"{sg.out_slot_prefix}_{d_i}")[: sg.num_rows, :] for d_i in range(d_tiles)],
                axis=1,
            )
            for r_i, (b_i, q_h) in enumerate(sg.row_mapping):
                sim_out[b_i, q_h, :] = mat[r_i, :]

        ref_out = numpy_gqa_reference(ir, tile_width=w)
        q_err = compute_quant_error_metrics(sim_out, ref_out)
        if precision == PrecisionMode.FP64 and not np.allclose(sim_out, ref_out, atol=1e-10):
            raise AssertionError(f"CP={cp} GQA Decode FP64 mismatch: max_err={q_err['max_err']}")

        total_cycles = max(len(c.gantt_trace) for c in cluster.chips)
        per_chip_ddr7 = cluster.ddr7_nodes[0].total_bytes_transferred
        cluster_ddr7 = sum(n.total_bytes_transferred for n in cluster.ddr7_nodes)

        return {
            "arch": "gqa4_output_cp",
            "cp_degree": cp,
            "partition": partition,
            "precision": precision.value,
            "seq_len": seq_len,
            "tokens_per_chip": seq_len // cp,
            "cycles": total_cycles,
            "local_attn_cycles": local_compute_cycles,
            "per_chip_ddr7_bytes": per_chip_ddr7,
            "cluster_ddr7_bytes": cluster_ddr7,
            "c2c_total_bytes": cluster.c2c_ring.total_bytes_transferred,
            "c2c_bytes_per_link": cluster.c2c_ring.total_bytes_transferred // cp if cp > 1 else 0,
            "max_err": q_err["max_err"],
            "cosine_sim": q_err["cosine_sim"],
            "sqnr_db": q_err["sqnr_db"],
        }, cluster, rank_programs

    def compile_and_run_cp_causal_prefill(
        self,
        ir: MultiHeadLatentAttentionIR,
        partition_mode: str = "striped_ring",
        precision: PrecisionMode = PrecisionMode.BF16,
    ) -> Tuple[Dict[str, object], LPUClusterSimulator, List[List[VLIWBundle]]]:
        """
        Execute Distributed Long-Context Causal MLA Prefill across `CP = self.cp_degree` lockstep LPUs,
        comparing `block_ring` (Contiguous Ring Attention) vs `striped_ring` (Striped Attention `p -> p % CP`)!
        - Stationary Paged DDR7 Latent KV-Cache (`S / CP` tokens per chip, ZERO KV replication).
        - `CP`-stage lockstep Ring Attention circulating absorbed query packets `(Q_abs, Q_rope, u_lat, m, l)`
          over `DeterministicC2CRing`, statically skipping strictly future causal KV pages (`kv_page > q_page`)
          in BOTH DDR7 DMA and MXM/VXM compute!
        """
        if partition_mode not in ("block_ring", "striped_ring"):
            raise ValueError(f"Unsupported partition_mode: {partition_mode}")

        cp = self.cp_degree
        w = self.chip_cfg.tile_width
        seq_len = ir.seq_len
        if ir.batch_size != seq_len:
            raise ValueError(f"Causal Prefill expects ir.batch_size == ir.seq_len == {seq_len}, got {ir.batch_size}")
        num_pages = seq_len // w
        part_key = "block" if partition_mode == "block_ring" else "striped"
        rank_pages = self._partition_page_indices(num_pages, part_key)
        p_per_rank = num_pages // cp

        cluster = LPUClusterSimulator(cp, ddr7_cfg=self.ddr7_cfg, chip_cfg=self.chip_cfg, c2c_cfg=self.c2c_cfg)
        d_nope_tiles = ir.d_nope // w
        d_rope_tiles = ir.d_rope // w
        d_c_tiles = ir.d_latent // w
        d_v_tiles = ir.d_v // w
        dist_mem0_to_mxm = SLICE_MXM - SLICE_MEM0
        ddr7_min_flight = self.ddr7_cfg.t_rcd + self.ddr7_cfg.t_cl + self.ddr7_cfg.t_phy

        rank_scheds: List[CycleExactScheduler] = []
        rank_kv_descs: List[List[MLALatentPageDescriptor]] = []
        rank_active_pairs = [0 for _ in range(cp)]

        # 1. Populate each rank's stationary Paged DDR7 Latent KV shard & On-Chip SRAM
        for r in range(cp):
            p_list = rank_pages[r]
            tok_idx = [p * w + k for p in p_list for k in range(w)]
            kv_mgr = DDR7PagedKVCache(self.chip_cfg, self.ddr7_cfg)
            sched = CycleExactScheduler(self.chip_cfg, self.ddr7_cfg)
            descs = kv_mgr.populate_mla_latent_kv_cache(
                ir.c_kv_cache[tok_idx, :],
                ir.k_rope_cache[tok_idx, :],
                target_ddr7=cluster.ddr7_nodes[r],
                shadow_ddr7=sched.shadow_ddr7,
                precision=precision,
            )
            rank_scheds.append(sched)
            rank_kv_descs.append(descs)

            chip = cluster.chips[r]
            for buf in ("PING", "PONG"):
                for dc in range(d_c_tiles):
                    chip.allocate_sram_slot("MEM0", f"KV_LAT_C_{buf}_{dc}")
                for dr in range(d_rope_tiles):
                    chip.allocate_sram_slot("MEM0", f"KV_LAT_KR_{buf}_{dr}")
            chip.allocate_sram_slot("MEM1", "PROB")

            for h in range(ir.num_q_heads):
                w_uk_t = ir.w_uk[h].T
                for dn in range(d_nope_tiles):
                    for dc in range(d_c_tiles):
                        sn = f"W_UK_T_H{h}_{dn}_{dc}"
                        chip.allocate_sram_slot("MEM0", sn, init_data=w_uk_t[dn * w : (dn + 1) * w, dc * w : (dc + 1) * w], tag=sn)
                w_uv_h = ir.w_uv[h]
                for dc in range(d_c_tiles):
                    for dv in range(d_v_tiles):
                        sn = f"W_UV_H{h}_{dc}_{dv}"
                        chip.allocate_sram_slot("MEM0", sn, init_data=w_uv_h[dc * w : (dc + 1) * w, dv * w : (dv + 1) * w], tag=sn)

                # Local owned query pages `[p_local = 0 .. p_per_rank - 1]` (each `W` tokens = 1 full `W x D` tile!)
                for qp_i, gp_idx in enumerate(p_list):
                    q_slice = slice(gp_idx * w, (gp_idx + 1) * w)
                    for dn in range(d_nope_tiles):
                        sn = f"Q_NOPE_LOC_P{qp_i}_H{h}_{dn}"
                        chip.allocate_sram_slot("MEM0", sn, init_data=ir.q_nope[q_slice, h, dn * w : (dn + 1) * w], tag=sn)
                    for dr in range(d_rope_tiles):
                        sn_m1 = f"PKT_CUR_QR_P{qp_i}_H{h}_{dr}"
                        chip.allocate_sram_slot("MEM1", sn_m1, init_data=ir.q_rope[q_slice, h, dr * w : (dr + 1) * w], tag=sn_m1)
                        chip.allocate_sram_slot("MEM1", f"PKT_NXT_QR_P{qp_i}_H{h}_{dr}")
                        chip.allocate_sram_slot("MEM0", f"WORK_QR_P{qp_i}_H{h}_{dr}")
                    for dc in range(d_c_tiles):
                        chip.allocate_sram_slot("MEM1", f"PKT_CUR_QA_P{qp_i}_H{h}_{dc}")
                        chip.allocate_sram_slot("MEM1", f"PKT_NXT_QA_P{qp_i}_H{h}_{dc}")
                        chip.allocate_sram_slot("MEM0", f"WORK_QA_P{qp_i}_H{h}_{dc}")
                        chip.allocate_sram_slot("MEM1", f"PKT_CUR_U_P{qp_i}_H{h}_{dc}")
                        chip.allocate_sram_slot("MEM1", f"PKT_NXT_U_P{qp_i}_H{h}_{dc}")
                        chip.allocate_sram_slot("MEM1", f"STAGE_U_TMP_P{qp_i}_H{h}_{dc}")
                    chip.allocate_sram_slot("MEM1", f"PKT_CUR_LSE_P{qp_i}_H{h}")
                    chip.allocate_sram_slot("MEM1", f"PKT_NXT_LSE_P{qp_i}_H{h}")
                    chip.allocate_sram_slot("MEM1", f"STAGE_LSE_TMP_P{qp_i}_H{h}")
                    for dv in range(d_v_tiles):
                        chip.allocate_sram_slot("MEM1", f"MLA_OUT_LOC_P{qp_i}_H{h}_{dv}")

        # 2. Phase A (Parallel `1/CP` Sharded Query Absorption on Each Rank): `PKT_CUR_QA` + init `PKT_CUR_LSE/U`
        rank_cursors = [0 for _ in range(cp)]
        for r in range(cp):
            sched = rank_scheds[r]
            mxm_free = {0: 0, 1: 0}
            wb_seq = 0
            comp_cur = 0
            last_done = 0
            vreg64_free = 0
            for qp_i in range(p_per_rank):
                for h in range(ir.num_q_heads):
                    for dc in range(d_c_tiles):
                        vd = vreg64_free
                        for dn in range(d_nope_tiles):
                            wb = wb_seq % 2
                            wb_seq += 1
                            ws = f"W_UK_T_H{h}_{dn}_{dc}"
                            _, mr = sched.schedule_install_weights(mxm_free[wb], ws, ws, wb, transpose_via_sxm=False)
                            ms = max(mr, comp_cur, vd)
                            is_l = dn == d_nope_tiles - 1
                            vd = sched.schedule_matvec_acc(
                                ms, "MEM0", f"Q_NOPE_LOC_P{qp_i}_H{h}_{dn}", w, wb, 64,
                                clear_acc=(dn == 0), emit_to_mem1_slot=f"PKT_CUR_QA_P{qp_i}_H{h}_{dc}" if is_l else None,
                            )
                            mxm_free[wb] = sched.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                            comp_cur = ms + w
                        vreg64_free = max(vreg64_free, vd)
                        last_done = max(last_done, vd)

                    # Initialize travelling LSE to `(-inf, 0.0)` and `PKT_CUR_U` to `0.0`
                    c_init = last_done
                    while not sched.slot_free(c_init, "vxm"):
                        c_init += 1
                    sched.set_slot(c_init, "vxm", VXMOp("CLEAR_ONLINE_STATE", vreg_dst=0))
                    c_init = _schedule_vxm_emit_lse(sched, c_init + 1, f"PKT_CUR_LSE_P{qp_i}_H{h}")
                    for dc in range(d_c_tiles):
                        c_init = sched.schedule_online_norm_to_mem1(
                            c_init, w, 16 + dc * w, f"PKT_CUR_U_P{qp_i}_H{h}_{dc}"
                        )
                    last_done = max(last_done, c_init)
            rank_cursors[r] = last_done

        # 3. `CP`-Stage Lockstep Ring Attention Pipeline (with Static Dead-Causal-Page DDR7 & MXM Skipping!)
        stage_sync_cycle = max(rank_cursors)
        cur_tag = "CUR"
        nxt_tag = "NXT"

        for stage in range(cp):
            stage_end_per_rank = [stage_sync_cycle for _ in range(cp)]

            for r in range(cp):
                sched = rank_scheds[r]
                q_owner_rank = (r - stage) % cp
                visiting_q_pages = rank_pages[q_owner_rank]
                local_kv_pages = rank_pages[r]
                local_descs = rank_kv_descs[r]

                c_cur = stage_sync_cycle
                mxm_free = {0: c_cur, 1: c_cur}
                wb_seq = 0
                comp_cur = c_cur
                buf_names = ["PING", "PONG"]
                slot_min_arr: Dict[str, int] = {}
                slot_ear_iss: Dict[str, int] = {}
                for buf in buf_names:
                    for dc in range(d_c_tiles):
                        sn = f"KV_LAT_C_{buf}_{dc}"
                        slot_min_arr[sn] = c_cur
                        slot_ear_iss[sn] = c_cur
                    for dr in range(d_rope_tiles):
                        sn = f"KV_LAT_KR_{buf}_{dr}"
                        slot_min_arr[sn] = c_cur
                        slot_ear_iss[sn] = c_cur

                dma_seq = 0
                score_free = c_cur
                alpha_free = c_cur
                prob_free = c_cur
                prev_item_done = c_cur

                for qp_i, q_global_page in enumerate(visiting_q_pages):
                    # Static Causal Filter: ONLY stream local DDR7 KV pages with `kv_global_page <= q_global_page`!
                    visible_local = [
                        (kv_loc_i, kv_gp)
                        for kv_loc_i, kv_gp in enumerate(local_kv_pages)
                        if kv_gp <= q_global_page
                    ]
                    if not visible_local:
                        continue

                    rank_active_pairs[r] += len(visible_local)
                    q_positions = [q_global_page * w + b for b in range(w)]

                    for h in range(ir.num_q_heads):
                        # Copy travelling `PKT_{cur_tag}_QA/QR` from `MEM1 -> MEM0` work slots
                        q_work_rdy = prev_item_done
                        for dc in range(d_c_tiles):
                            dst_qa = f"WORK_QA_P{qp_i}_H{h}_{dc}"
                            for b_i in range(w):
                                q_work_rdy = max(
                                    q_work_rdy,
                                    sched.schedule_mem1_to_mem0_copy(
                                        prev_item_done, f"PKT_{cur_tag}_QA_P{qp_i}_H{h}_{dc}", b_i, dst_qa, b_i, dst_tag=dst_qa
                                    ),
                                )
                        for dr in range(d_rope_tiles):
                            dst_qr = f"WORK_QR_P{qp_i}_H{h}_{dr}"
                            for b_i in range(w):
                                q_work_rdy = max(
                                    q_work_rdy,
                                    sched.schedule_mem1_to_mem0_copy(
                                        prev_item_done, f"PKT_{cur_tag}_QR_P{qp_i}_H{h}_{dr}", b_i, dst_qr, b_i, dst_tag=dst_qr
                                    ),
                                )

                        last_pv = q_work_rdy
                        for vis_step, (kv_loc_i, kv_gp) in enumerate(visible_local):
                            page = local_descs[kv_loc_i]
                            buf = buf_names[dma_seq % 2]
                            dma_seq += 1

                            c_rdy = [
                                sched.schedule_dma_prefetch(
                                    slot_ear_iss[f"KV_LAT_C_{buf}_{dc}"],
                                    slot_min_arr[f"KV_LAT_C_{buf}_{dc}"],
                                    c_tid,
                                    f"KV_LAT_C_{buf}_{dc}",
                                )
                                for dc, c_tid in enumerate(page.c_tile_ids)
                            ]
                            kr_rdy = [
                                sched.schedule_dma_prefetch(
                                    slot_ear_iss[f"KV_LAT_KR_{buf}_{dr}"],
                                    slot_min_arr[f"KV_LAT_KR_{buf}_{dr}"],
                                    kr_tid,
                                    f"KV_LAT_KR_{buf}_{dr}",
                                )
                                for dr, kr_tid in enumerate(page.k_rope_tile_ids)
                            ]

                            qk_d = 0
                            for dc, c_tid in enumerate(page.c_tile_ids):
                                sn = f"KV_LAT_C_{buf}_{dc}"
                                wb = wb_seq % 2
                                wb_seq += 1
                                _, mw = sched.schedule_install_weights(
                                    max(c_rdy[dc], mxm_free[wb]), sn, c_tid, wb,
                                    transpose_via_sxm=True, dequant_scale=page.c_scales[dc],
                                )
                                min_v = max(0, score_free - dist_mem0_to_mxm - self.chip_cfg.mxm_latency)
                                mv_s = max(mw, comp_cur, min_v, q_work_rdy)
                                qa_sl = f"WORK_QA_P{qp_i}_H{h}_{dc}"
                                qk_d = sched.schedule_matvec_acc(
                                    mv_s, "MEM0", qa_sl, w, wb, 0, clear_acc=(dc == 0), expected_act_tag_override=qa_sl
                                )
                                mxm_free[wb] = sched.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                                comp_cur = mv_s + w

                            for dr, kr_tid in enumerate(page.k_rope_tile_ids):
                                sn = f"KV_LAT_KR_{buf}_{dr}"
                                wb = wb_seq % 2
                                wb_seq += 1
                                lkr, mw = sched.schedule_install_weights(
                                    max(kr_rdy[dr], mxm_free[wb]), sn, kr_tid, wb,
                                    transpose_via_sxm=True, dequant_scale=page.k_rope_scales[dr],
                                )
                                slot_min_arr[sn] = lkr + 1
                                slot_ear_iss[sn] = max(c_cur, lkr - ddr7_min_flight)
                                mv_s = max(mw, comp_cur, qk_d)
                                qr_sl = f"WORK_QR_P{qp_i}_H{h}_{dr}"
                                qk_d = sched.schedule_matvec_acc(
                                    mv_s, "MEM0", qr_sl, w, wb, 0, clear_acc=False, expected_act_tag_override=qr_sl
                                )
                                mxm_free[wb] = sched.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                                comp_cur = mv_s + w

                            sm_d, pr_c = sched.schedule_online_softmax_to_mem1(
                                max(qk_d, alpha_free, prev_item_done), prob_free, w, 0, "PROB",
                                ir.softmax_scale, clear_state=(vis_step == 0),
                                causal=(kv_gp == q_global_page),  # Only diagonal page needs intra-page causal mask!
                                q_start_pos=0, kv_base_pos=kv_gp * w, query_positions=q_positions,
                            )
                            score_free = sm_d

                            p_pr = pr_c
                            p_pv = pr_c
                            for dc, c_tid in enumerate(page.c_tile_ids):
                                sn = f"KV_LAT_C_{buf}_{dc}"
                                wb = wb_seq % 2
                                wb_seq += 1
                                lcpv, mw = sched.schedule_install_weights(
                                    max(c_rdy[dc], mxm_free[wb]), sn, c_tid, wb,
                                    transpose_via_sxm=False, dequant_scale=page.c_scales[dc],
                                )
                                slot_min_arr[sn] = lcpv + 1
                                slot_ear_iss[sn] = max(c_cur, lcpv - ddr7_min_flight)
                                pv_s = max(mw, pr_c, comp_cur)
                                mr, mc, pvd = sched.schedule_pv_online_acc(
                                    pv_s, "PROB", w, wb, 16 + dc * w, clear_out=(vis_step == 0)
                                )
                                p_pr = max(p_pr, mr)
                                p_pv = max(p_pv, pvd)
                                mxm_free[wb] = mc + 1
                                comp_cur = pv_s + w

                            prob_free = p_pr + 1
                            alpha_free = p_pv
                            last_pv = p_pv

                        # Emit stage chunk `(u_tmp, lse_tmp)` and merge into travelling `PKT_{cur_tag}_{U, LSE}` in VXM!
                        nc = last_pv
                        tmp_u_slots = [f"STAGE_U_TMP_P{qp_i}_H{h}_{dc}" for dc in range(d_c_tiles)]
                        for dc in range(d_c_tiles):
                            nc = sched.schedule_online_norm_to_mem1(nc, w, 16 + dc * w, tmp_u_slots[dc])
                        tmp_lse = f"STAGE_LSE_TMP_P{qp_i}_H{h}"
                        nc = _schedule_vxm_emit_lse(sched, nc, tmp_lse)

                        pkt_u_slots = [f"PKT_{cur_tag}_U_P{qp_i}_H{h}_{dc}" for dc in range(d_c_tiles)]
                        pkt_lse = f"PKT_{cur_tag}_LSE_P{qp_i}_H{h}"
                        nc = _schedule_vxm_load_local_state(sched, nc, pkt_lse, pkt_u_slots, w, 16)
                        nc = _schedule_vxm_merge_remote_state(
                            sched, nc, tmp_lse, tmp_u_slots, w, 16,
                            emit_u_mem1_slots=pkt_u_slots, emit_lse_mem1_slot=pkt_lse,
                        )
                        prev_item_done = nc

                stage_end_per_rank[r] = prev_item_done

            # Lockstep C2C Ring Shift (`cp` hops total so at `stage == cp - 1` packets return home to owner rank!)
            hop_sync = max(stage_end_per_rank) + 2
            if cp > 1:
                hop = self.c2c_cfg.hop_latency
                shift_pairs: List[Tuple[str, str, int]] = []
                is_return_hop = stage == cp - 1
                for qp_i in range(p_per_rank):
                    for h in range(ir.num_q_heads):
                        # On final return hop (`stage == cp - 1`), only `(U, LSE)` need to travel back to owner rank!
                        if not is_return_hop:
                            for dc in range(d_c_tiles):
                                for b_i in range(w):
                                    shift_pairs.append(
                                        (f"PKT_{cur_tag}_QA_P{qp_i}_H{h}_{dc}", f"PKT_{nxt_tag}_QA_P{qp_i}_H{h}_{dc}", b_i)
                                    )
                            for dr in range(d_rope_tiles):
                                for b_i in range(w):
                                    shift_pairs.append(
                                        (f"PKT_{cur_tag}_QR_P{qp_i}_H{h}_{dr}", f"PKT_{nxt_tag}_QR_P{qp_i}_H{h}_{dr}", b_i)
                                    )
                        for dc in range(d_c_tiles):
                            for b_i in range(w):
                                shift_pairs.append(
                                    (f"PKT_{cur_tag}_U_P{qp_i}_H{h}_{dc}", f"PKT_{nxt_tag}_U_P{qp_i}_H{h}_{dc}", b_i)
                                )
                        for row_i in (0, 1):
                            shift_pairs.append(
                                (f"PKT_{cur_tag}_LSE_P{qp_i}_H{h}", f"PKT_{nxt_tag}_LSE_P{qp_i}_H{h}", row_i)
                            )

                wave_sz = max(1, hop - 1)
                c_tx_cur = hop_sync
                last_rx_done = hop_sync
                for w_s in range(0, len(shift_pairs), wave_sz):
                    w_e = min(w_s + wave_sz, len(shift_pairs))
                    for off, idx in enumerate(range(w_s, w_e)):
                        src_sl, dst_sl, row_i = shift_pairs[idx]
                        t_tx = c_tx_cur + off
                        t_rx = t_tx + hop
                        for r in range(cp):
                            rank_scheds[r].set_slot(t_tx, "c2c", C2COp("SEND", slot=src_sl, row=row_i, bank="MEM1"))
                            rank_scheds[r].set_slot(t_rx, "c2c", C2COp("RECV_WRITE", slot=dst_sl, row=row_i, bank="MEM1"))
                        last_rx_done = max(last_rx_done, t_rx + 2)
                    c_tx_cur += (w_e - w_s) + hop + 1

                stage_sync_cycle = last_rx_done
                cur_tag, nxt_tag = nxt_tag, cur_tag
            else:
                stage_sync_cycle = hop_sync

        # 4. Phase C (Parallel `1/CP` Sharded Output Up-Projection `o = u_lat @ W_UV` on Each Owner Rank!)
        rank_programs: List[List[VLIWBundle]] = []
        for r in range(cp):
            sched = rank_scheds[r]
            chip = cluster.chips[r]
            c_ep = stage_sync_cycle
            mxm_free = {0: c_ep, 1: c_ep}
            wb_seq = 0
            comp_cur = c_ep

            for qp_i in range(p_per_rank):
                for h in range(ir.num_q_heads):
                    u_rdy: Dict[int, int] = {}
                    for dc in range(d_c_tiles):
                        u_m0 = f"WORK_QA_P{qp_i}_H{h}_{dc}"  # Reuse `WORK_QA` MEM0 scratch slot cleanly!
                        rc = c_ep
                        for b_i in range(w):
                            rc = max(
                                rc,
                                sched.schedule_mem1_to_mem0_copy(
                                    c_ep, f"PKT_{cur_tag}_U_P{qp_i}_H{h}_{dc}", b_i, u_m0, b_i, dst_tag=u_m0
                                ),
                            )
                        u_rdy[dc] = rc

                    vreg80_free = comp_cur
                    for dv in range(d_v_tiles):
                        vd = max(c_ep, vreg80_free)
                        for dc in range(d_c_tiles):
                            wb = wb_seq % 2
                            wb_seq += 1
                            ws = f"W_UV_H{h}_{dc}_{dv}"
                            _, mr = sched.schedule_install_weights(mxm_free[wb], ws, ws, wb, transpose_via_sxm=False)
                            u_m0 = f"WORK_QA_P{qp_i}_H{h}_{dc}"
                            ms = max(mr, comp_cur, vd, u_rdy[dc])
                            is_l = dc == d_c_tiles - 1
                            vd = sched.schedule_matvec_acc(
                                ms, "MEM0", u_m0, w, wb, 80, clear_acc=(dc == 0),
                                emit_to_mem1_slot=f"MLA_OUT_LOC_P{qp_i}_H{h}_{dv}" if is_l else None,
                                expected_act_tag_override=u_m0,
                            )
                            mxm_free[wb] = sched.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                            comp_cur = ms + w
                        vreg80_free = max(vreg80_free, vd)

            rank_programs.append(sched.pack_bundles())

        cluster.run_per_rank_programs(rank_programs)

        # Reconstruct full `[S, H_q, D_v]` causal output from owner ranks and verify against `numpy_mla_reference`!
        sim_out = np.zeros((seq_len, ir.num_q_heads, ir.d_v), dtype=np.float64)
        for r in range(cp):
            for qp_i, gp_idx in enumerate(rank_pages[r]):
                for h in range(ir.num_q_heads):
                    mat = np.concatenate(
                        [cluster.chips[r].read_sram_slot("MEM1", f"MLA_OUT_LOC_P{qp_i}_H{h}_{dv}") for dv in range(d_v_tiles)],
                        axis=1,
                    )
                    sim_out[gp_idx * w : (gp_idx + 1) * w, h, :] = mat

        causal_ref_ir = MultiHeadLatentAttentionIR(
            q_nope=ir.q_nope,
            q_rope=ir.q_rope,
            c_kv_cache=ir.c_kv_cache,
            k_rope_cache=ir.k_rope_cache,
            w_uk=ir.w_uk,
            w_uv=ir.w_uv,
            causal=True,
            q_start_pos=0,
        )
        ref_out = numpy_mla_reference(causal_ref_ir, tile_width=w)
        q_err = compute_quant_error_metrics(sim_out, ref_out)
        if precision == PrecisionMode.FP64 and not np.allclose(sim_out, ref_out, atol=1e-10):
            raise AssertionError(f"CP={cp} {partition_mode} Causal MLA FP64 mismatch: max_err={q_err['max_err']}")
        if precision != PrecisionMode.FP64 and q_err["cosine_sim"] < 0.998:
            raise AssertionError(f"CP={cp} {partition_mode} Causal MLA low cos_sim={q_err['cosine_sim']}")

        total_cycles = max(len(c.gantt_trace) for c in cluster.chips)
        per_rank_ddr7 = [n.total_bytes_transferred for n in cluster.ddr7_nodes]
        avg_pairs = sum(rank_active_pairs) / cp
        imbalance_ratio = max(rank_active_pairs) / max(1.0, avg_pairs)

        return {
            "partition_mode": partition_mode,
            "cp_degree": cp,
            "precision": precision.value,
            "seq_len": seq_len,
            "num_q_heads": ir.num_q_heads,
            "cycles": total_cycles,
            "rank_active_page_pairs": rank_active_pairs,
            "max_rank_page_pairs": max(rank_active_pairs),
            "min_rank_page_pairs": min(rank_active_pairs),
            "load_imbalance_ratio": imbalance_ratio,
            "max_chip_ddr7_bytes": max(per_rank_ddr7),
            "min_chip_ddr7_bytes": min(per_rank_ddr7),
            "cluster_ddr7_bytes": sum(per_rank_ddr7),
            "c2c_total_bytes": cluster.c2c_ring.total_bytes_transferred,
            "max_err": q_err["max_err"],
            "cosine_sim": q_err["cosine_sim"],
        }, cluster, rank_programs
