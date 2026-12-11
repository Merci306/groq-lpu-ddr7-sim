"""Mixture-of-Experts (MoE) Deterministic C2C All-to-All Dispatch/Combine & Sparse-Active DDR7 Compiler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..config import C2CConfig, ChipConfig, DDR7Config
from ..hardware.cluster import LPUClusterSimulator
from ..isa.bundle import VLIWBundle
from ..isa.instructions import C2COp
from ..quantization import PrecisionMode
from .ir import SwiGLUGraphIR, numpy_swiglu_reference
from .layout_pass import DDR7LayoutPass
from .pipeline_parallel import _ChipTimelineState
from .scheduler import CycleExactScheduler


@dataclass
class MoELayerIR:
    """
    Expert-Parallel Mixture-of-Experts (MoE) Layer IR across `EP = len(rank_inputs)` LPU+DDR7 chips:
    - `experts`: `E` SwiGLU expert weight blocks (`E % EP == 0`; Expert `e` resides in DDR7 of `rank = e // (E // EP)`).
    - `rank_inputs`: Per-rank local input token activations `[B_local, D]`.
    - `topk_experts`: Per-rank selected expert IDs `[B_local, top_k]` in `0 .. E-1`.
    - `topk_scales`: Per-rank normalized router gating weights `[B_local, top_k]`.
    """

    experts: List[SwiGLUGraphIR]
    rank_inputs: List[np.ndarray]
    topk_experts: List[np.ndarray]
    topk_scales: List[np.ndarray]

    @property
    def ep_degree(self) -> int:
        return len(self.rank_inputs)

    @property
    def num_experts(self) -> int:
        return len(self.experts)

    @property
    def experts_per_rank(self) -> int:
        if self.num_experts % self.ep_degree != 0:
            raise ValueError(f"num_experts={self.num_experts} must be divisible by ep_degree={self.ep_degree}")
        return self.num_experts // self.ep_degree


def build_synthetic_moe_ir(
    ep_degree: int = 4,
    experts_per_rank: int = 2,
    local_batch: int = 4,
    d_dim: int = 16,
    n_dim: int = 32,
    top_k: int = 2,
    skew_hot_expert_prob: float = 0.0,
    seed: int = 512,
) -> MoELayerIR:
    rng = np.random.default_rng(seed)
    num_experts = ep_degree * experts_per_rank
    experts = [
        SwiGLUGraphIR(
            x=np.zeros((1, d_dim), dtype=np.float64),
            w_gate=rng.normal(0.0, 0.35, size=(d_dim, n_dim)),
            w_up=rng.normal(0.0, 0.35, size=(d_dim, n_dim)),
            w_down_t=rng.normal(0.0, 0.35, size=(d_dim, n_dim)),
        )
        for _ in range(num_experts)
    ]
    w_router = rng.normal(0.0, 0.6, size=(d_dim, num_experts))

    rank_inputs: List[np.ndarray] = []
    topk_experts: List[np.ndarray] = []
    topk_scales: List[np.ndarray] = []

    for r in range(ep_degree):
        x_r = rng.normal(0.0, 0.5, size=(local_batch, d_dim))
        logits = x_r @ w_router
        if skew_hot_expert_prob <= 1e-9:
            idx_mat = np.zeros((local_batch, top_k), dtype=np.int64)
            sc_mat = np.zeros((local_batch, top_k), dtype=np.float64)
            for b in range(local_batch):
                global_tok = r * local_batch + b
                chosen = [(global_tok * top_k + k) % num_experts for k in range(top_k)]
                idx_mat[b, :] = chosen
                sub_l = logits[b, chosen]
                ex = np.exp(sub_l - np.max(sub_l))
                sc_mat[b, :] = ex / np.sum(ex)
        else:
            logits[:, 0] += 8.0 * skew_hot_expert_prob
            if num_experts > 1 and top_k >= 2:
                logits[:, 1] += 6.5 * skew_hot_expert_prob
            idx_mat = np.argsort(-logits, axis=1)[:, :top_k]
            sc_mat = np.zeros((local_batch, top_k), dtype=np.float64)
            for b in range(local_batch):
                sub_l = logits[b, idx_mat[b]]
                ex = np.exp(sub_l - np.max(sub_l))
                sc_mat[b, :] = ex / np.sum(ex)

        rank_inputs.append(x_r)
        topk_experts.append(idx_mat)
        topk_scales.append(sc_mat)

    return MoELayerIR(
        experts=experts,
        rank_inputs=rank_inputs,
        topk_experts=topk_experts,
        topk_scales=topk_scales,
    )


def numpy_moe_reference(ir: MoELayerIR) -> List[np.ndarray]:
    """Exact FP64 NumPy Top-K Mixture-of-Experts ground-truth reference returning per-rank `[B_local, D]` outputs."""
    outputs: List[np.ndarray] = []
    for r in range(ir.ep_degree):
        x_r = ir.rank_inputs[r]
        b_loc, d_dim = x_r.shape
        y_r = np.zeros((b_loc, d_dim), dtype=np.float64)
        for b in range(b_loc):
            tok_vec = x_r[b : b + 1, :]
            for k_idx in range(ir.topk_experts[r].shape[1]):
                exp_id = int(ir.topk_experts[r][b, k_idx])
                alpha = float(ir.topk_scales[r][b, k_idx])
                exp_ir = ir.experts[exp_id]
                step_ir = SwiGLUGraphIR(
                    x=tok_vec, w_gate=exp_ir.w_gate, w_up=exp_ir.w_up, w_down_t=exp_ir.w_down_t
                )
                y_r[b, :] += alpha * numpy_swiglu_reference(step_ir)[0]
        outputs.append(y_r)
    return outputs


class MoEDeterministicAllToAllCompiler:
    """
    Groq-style Zero-FIFO Deterministic MoE Expert-Parallel Compiler (`EP = 1, 2, 4, 8`):
    1. `exact_sparse_alltoall`:
       - Exact conflict-free C2C All-to-All token dispatch compiled from router Top-K metadata;
       - Inactive-Expert Off-Chip DDR7 Skipping (0 DDR7 bursts for 0-token experts);
       - Fused VXM Gate Scaling + In-Flight C2C `RECV_ACC` Combine.
    2. `capacity_padded_static`:
       - Static worst-case capacity envelope baseline padding every expert to uniform worst-case load.
    """

    def __init__(
        self,
        ep_degree: int,
        ddr7_cfg: Optional[DDR7Config] = None,
        chip_cfg: Optional[ChipConfig] = None,
        c2c_cfg: Optional[C2CConfig] = None,
    ):
        self.ep_degree = ep_degree
        self.chip_cfg = chip_cfg or ChipConfig()
        self.ddr7_cfg = ddr7_cfg or DDR7Config()
        self.c2c_cfg = c2c_cfg or C2CConfig()
        self.layout_pass = DDR7LayoutPass(self.chip_cfg, self.ddr7_cfg)

    def _schedule_expert_chunk(
        self,
        st: _ChipTimelineState,
        exp_ir: SwiGLUGraphIR,
        tmap: Dict[str, List[List[str]]],
        chunk_rows: int,
        row_alphas: List[float],
        in_slot_prefix: str,
        in_ready_cycle: int,
        out_slot_prefix: str,
    ) -> Dict[Tuple[int, int], int]:
        w = self.chip_cfg.tile_width
        k_dim, n_dim = exp_ir.w_gate.shape
        d_dim, _ = exp_ir.w_down_t.shape
        k_tiles, n_tiles, d_tiles = k_dim // w, n_dim // w, d_dim // w
        ddr7_min_flight = self.ddr7_cfg.t_rcd + self.ddr7_cfg.t_cl + self.ddr7_cfg.t_phy
        ping_pong = ["W_PING", "W_PONG"]

        hidden_ready: Dict[str, int] = {}
        out_row_ready: Dict[Tuple[int, int], int] = {}

        tasks = []
        for j in range(n_tiles):
            for i in range(k_tiles):
                tasks.append(("GATE", tmap["W_gate"][i][j], False, "MEM0", f"{in_slot_prefix}_{i}", 0, i == 0, None, None))
            for i in range(k_tiles):
                post_hid = f"HID_{j}" if i == k_tiles - 1 else None
                tasks.append(("UP", tmap["W_up"][i][j], False, "MEM0", f"{in_slot_prefix}_{i}", 16, i == 0, None, post_hid))
        for m in range(d_tiles):
            for j in range(n_tiles):
                emit_out = f"{out_slot_prefix}_{m}" if j == n_tiles - 1 else None
                tasks.append(("DOWN", tmap["W_down_t"][m][j], True, "MEM1", f"HID_{j}", 32, j == 0, emit_out, None))

        for kind, tid, need_t, a_bank, a_slot, vbase, clr, emit_s, post_hid in tasks:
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

            mv_earliest = max(mxm_w_ready_c, st.compute_cursor)
            if kind in ("GATE", "UP"):
                mv_earliest = max(mv_earliest, in_ready_cycle)
                exp_tag = a_slot
                row_scales = None
            else:
                mv_earliest = max(mv_earliest, hidden_ready[a_slot])
                exp_tag = None
                row_scales = row_alphas

            done_c = st.scheduler.schedule_matvec_acc(
                earliest_cycle=mv_earliest,
                act_bank=a_bank,
                act_slot=a_slot,
                batch_rows=chunk_rows,
                w_bank=w_bank,
                vreg_base=vbase,
                clear_acc=clr,
                emit_to_mem1_slot=emit_s,
                expected_act_tag_override=exp_tag,
                per_row_vxm_scales=row_scales,
            )

            if kind == "DOWN" and emit_s is not None:
                m_idx = int(emit_s.rsplit("_", 1)[1])
                for c_chk in range(mv_earliest, done_c + 1):
                    m1_op = st.scheduler.bundles.get(c_chk, {}).get("mem1")
                    if m1_op is not None and m1_op.kind == "WRITE" and m1_op.slot == emit_s:
                        out_row_ready[(m_idx, m1_op.row)] = c_chk + 1

            st.mxm_bank_free_for_iw[w_bank] = mv_earliest + chunk_rows + 2
            st.compute_cursor = max(st.compute_cursor, mv_earliest + chunk_rows)

            if post_hid is not None:
                silu_done = st.scheduler.schedule_silu_mul_to_mem1(
                    earliest_cycle=done_c,
                    batch_rows=chunk_rows,
                    gate_vreg_base=0,
                    up_vreg_base=16,
                    dst_mem1_slot=post_hid,
                )
                hidden_ready[post_hid] = silu_done
                st.compute_cursor = max(st.compute_cursor, silu_done - 1)

        return out_row_ready

    def compile_and_prepare(
        self,
        ir: MoELayerIR,
        cluster: LPUClusterSimulator,
        dispatch_mode: str = "exact_sparse_alltoall",
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> Tuple[List[List[VLIWBundle]], Dict[str, object]]:
        if dispatch_mode not in ("exact_sparse_alltoall", "capacity_padded_static"):
            raise ValueError(f"Unsupported MoE dispatch_mode: {dispatch_mode}")
        if cluster.num_chips != self.ep_degree or ir.ep_degree != self.ep_degree:
            raise ValueError("Cluster num_chips and ir.ep_degree must equal ep_degree")

        ep = self.ep_degree
        e_per_rank = ir.experts_per_rank
        num_experts = ir.num_experts
        w = self.chip_cfg.tile_width
        local_batch, d_dim = ir.rank_inputs[0].shape
        n_dim = ir.experts[0].w_gate.shape[1]
        d_tiles = d_dim // w
        n_tiles = n_dim // w

        states: List[_ChipTimelineState] = [
            _ChipTimelineState(scheduler=CycleExactScheduler(self.chip_cfg, self.ddr7_cfg))
            for _ in range(ep)
        ]
        expert_tmaps: Dict[int, Dict[str, List[List[str]]]] = {}

        for r in range(ep):
            chip = cluster.chips[r]
            chip.allocate_sram_slot("MEM0", "W_PING")
            chip.allocate_sram_slot("MEM0", "W_PONG")
            for j in range(n_tiles):
                chip.allocate_sram_slot("MEM1", f"HID_{j}")

            x_pad = np.zeros((w, d_dim), dtype=np.float64)
            x_pad[:local_batch, :] = ir.rank_inputs[r]
            for i in range(d_tiles):
                chip.allocate_sram_slot("MEM1", f"MOE_IN_{i}", init_data=x_pad[:, i * w : (i + 1) * w], tag=f"MOE_IN_{i}")
                chip.allocate_sram_slot(
                    "MEM1", f"MOE_OUT_{i}", init_data=np.zeros((w, w), dtype=np.float64), tag=f"MOE_OUT_{i}"
                )

            tile_offset = 0
            for le in range(e_per_rank):
                exp_id = r * e_per_rank + le
                tmap = self.layout_pass.apply(
                    ir.experts[exp_id],
                    cluster.ddr7_nodes[r],
                    states[r].scheduler.shadow_ddr7,
                    precision=precision,
                    prefix=f"E{exp_id}_",
                    base_tile_seq=tile_offset,
                )
                tile_offset += (d_tiles * n_tiles * 3) + 4
                expert_tmaps[exp_id] = tmap

        expert_assignments: List[List[Tuple[int, int, float, bool]]] = [[] for _ in range(num_experts)]
        top_k = ir.topk_experts[0].shape[1]
        for r in range(ep):
            for b in range(local_batch):
                for k_idx in range(top_k):
                    exp_id = int(ir.topk_experts[r][b, k_idx])
                    alpha = float(ir.topk_scales[r][b, k_idx])
                    expert_assignments[exp_id].append((r, b, alpha, False))

        real_counts_per_expert = [len(lst) for lst in expert_assignments]
        active_experts = sum(1 for cnt in real_counts_per_expert if cnt > 0)
        skipped_experts = num_experts - active_experts

        if dispatch_mode == "capacity_padded_static":
            max_cap = max(max(real_counts_per_expert), (ep * local_batch * top_k + num_experts - 1) // num_experts)
            for exp_id in range(num_experts):
                owner_r = exp_id // e_per_rank
                remote_r = (owner_r - 1) % ep if ep > 1 else owner_r
                while len(expert_assignments[exp_id]) < max_cap:
                    expert_assignments[exp_id].append((remote_r, 0, 0.0, True))

        expert_chunks: Dict[int, List[List[Tuple[int, int, float, bool]]]] = {}
        chunk_in_ready: Dict[Tuple[int, int], int] = {}

        # Phase A: Zero-FIFO C2C All-to-All Dispatch
        for exp_id in range(num_experts):
            assigns = expert_assignments[exp_id]
            if not assigns:
                expert_chunks[exp_id] = []
                continue
            owner_r = exp_id // e_per_rank
            chunks = [assigns[i : i + w] for i in range(0, len(assigns), w)]
            expert_chunks[exp_id] = chunks

            for c_idx, ch_list in enumerate(chunks):
                in_pref = f"EXP{exp_id}_C{c_idx}_IN"
                for i in range(d_tiles):
                    slot_name = f"{in_pref}_{i}"
                    cluster.chips[owner_r].allocate_sram_slot(
                        "MEM0", slot_name, init_data=np.zeros((w, w), dtype=np.float64), tag=slot_name
                    )

                max_arr = 0
                for row_in_c, (src_r, src_b, _, _) in enumerate(ch_list):
                    for i in range(d_tiles):
                        src_slot = f"MOE_IN_{i}"
                        dst_slot = f"{in_pref}_{i}"
                        if src_r == owner_r:
                            arr_c = states[owner_r].scheduler.schedule_mem1_to_mem0_copy(
                                earliest_cycle=0,
                                src_mem1_slot=src_slot,
                                src_row=src_b,
                                dst_mem0_slot=dst_slot,
                                dst_row=row_in_c,
                                dst_tag=dst_slot,
                            )
                            max_arr = max(max_arr, arr_c)
                        else:
                            hop = self.c2c_cfg.link_latency(src_r, owner_r)
                            c_tx = 0
                            while True:
                                c_rx = c_tx + hop
                                u_m1 = states[src_r].scheduler.bundles.get(c_tx, {}).get("mem1")
                                v_m0 = states[owner_r].scheduler.bundles.get(c_rx, {}).get("mem0")
                                u_ok = states[src_r].scheduler.slot_free(c_tx, "c2c") and not (
                                    u_m1 is not None and u_m1.kind == "WRITE" and u_m1.slot == src_slot and u_m1.row == src_b
                                )
                                v_ok = states[owner_r].scheduler.slot_free(c_rx, "c2c") and not (
                                    v_m0 is not None and v_m0.slot == dst_slot and v_m0.row == row_in_c
                                )
                                if u_ok and v_ok:
                                    states[src_r].scheduler.set_slot(
                                        c_tx,
                                        "c2c",
                                        C2COp(kind="SEND", slot=src_slot, row=src_b, bank="MEM1", dst_rank=owner_r),
                                    )
                                    states[owner_r].scheduler.set_slot(
                                        c_rx,
                                        "c2c",
                                        C2COp(
                                            kind="RECV_WRITE",
                                            slot=dst_slot,
                                            row=row_in_c,
                                            bank="MEM0",
                                            tag=dst_slot,
                                        ),
                                    )
                                    max_arr = max(max_arr, c_rx + 1)
                                    break
                                c_tx += 1
                chunk_in_ready[(exp_id, c_idx)] = max_arr

        # Phase B: Sparse-Active Expert DDR7 Streaming + Fused VXM Gate Scaling
        chunk_out_ready: Dict[Tuple[int, int], Dict[Tuple[int, int], int]] = {}
        for r in range(ep):
            for le in range(e_per_rank):
                exp_id = r * e_per_rank + le
                for c_idx, ch_list in enumerate(expert_chunks[exp_id]):
                    in_pref = f"EXP{exp_id}_C{c_idx}_IN"
                    out_pref = f"EXP{exp_id}_C{c_idx}_OUT"
                    alphas = [item[2] for item in ch_list]
                    o_map = self._schedule_expert_chunk(
                        st=states[r],
                        exp_ir=ir.experts[exp_id],
                        tmap=expert_tmaps[exp_id],
                        chunk_rows=len(ch_list),
                        row_alphas=alphas,
                        in_slot_prefix=in_pref,
                        in_ready_cycle=chunk_in_ready[(exp_id, c_idx)],
                        out_slot_prefix=out_pref,
                    )
                    chunk_out_ready[(exp_id, c_idx)] = o_map

        # Phase C1: Schedule ALL local on-chip VXM combines FIRST so local_combine_cursor[orig_r] is finalized
        local_combine_cursor = [st.compute_cursor for st in states]
        for exp_id in range(num_experts):
            owner_r = exp_id // e_per_rank
            for c_idx, ch_list in enumerate(expert_chunks[exp_id]):
                out_pref = f"EXP{exp_id}_C{c_idx}_OUT"
                o_map = chunk_out_ready[(exp_id, c_idx)]
                for row_in_c, (orig_r, orig_b, _, is_dummy) in enumerate(ch_list):
                    if owner_r != orig_r or is_dummy:
                        continue
                    for m_tile in range(d_tiles):
                        src_slot = f"{out_pref}_{m_tile}"
                        dst_slot = f"MOE_OUT_{m_tile}"
                        rdy_c = o_map[(m_tile, row_in_c)]
                        acc_done = states[orig_r].scheduler.schedule_mem1_accumulate(
                            earliest_cycle=max(rdy_c, local_combine_cursor[orig_r]),
                            src_mem1_slot=src_slot,
                            src_row=row_in_c,
                            acc_mem1_slot=dst_slot,
                            acc_row=orig_b,
                        )
                        local_combine_cursor[orig_r] = acc_done

        # Phase C2: Schedule ALL remote C2C `RECV_ACC` combines strictly after local_combine_cursor[orig_r]
        for exp_id in range(num_experts):
            owner_r = exp_id // e_per_rank
            for c_idx, ch_list in enumerate(expert_chunks[exp_id]):
                out_pref = f"EXP{exp_id}_C{c_idx}_OUT"
                o_map = chunk_out_ready[(exp_id, c_idx)]
                for row_in_c, (orig_r, orig_b, _, is_dummy) in enumerate(ch_list):
                    if owner_r == orig_r:
                        continue
                    if is_dummy and dispatch_mode != "capacity_padded_static":
                        continue
                    hop = self.c2c_cfg.link_latency(owner_r, orig_r)
                    for m_tile in range(d_tiles):
                        src_slot = f"{out_pref}_{m_tile}"
                        dst_slot = f"MOE_OUT_{m_tile}"
                        c_tx = max(o_map[(m_tile, row_in_c)], local_combine_cursor[orig_r] - hop)
                        while True:
                            c_rx = c_tx + hop
                            u_m1 = states[owner_r].scheduler.bundles.get(c_tx, {}).get("mem1")
                            v_m1 = states[orig_r].scheduler.bundles.get(c_rx, {}).get("mem1")
                            u_ok = states[owner_r].scheduler.slot_free(c_tx, "c2c") and not (
                                u_m1 is not None and u_m1.kind == "WRITE" and u_m1.slot == src_slot and u_m1.row == row_in_c
                            )
                            v_ok = (
                                c_rx >= local_combine_cursor[orig_r]
                                and states[orig_r].scheduler.slot_free(c_rx, "c2c")
                                and not (v_m1 is not None and v_m1.slot == dst_slot and v_m1.row == orig_b)
                            )
                            if u_ok and v_ok:
                                states[owner_r].scheduler.set_slot(
                                    c_tx,
                                    "c2c",
                                    C2COp(kind="SEND", slot=src_slot, row=row_in_c, bank="MEM1", dst_rank=orig_r),
                                )
                                states[orig_r].scheduler.set_slot(
                                    c_rx,
                                    "c2c",
                                    C2COp(kind="RECV_ACC", slot=dst_slot, row=orig_b, bank="MEM1"),
                                )
                                break
                            c_tx += 1

        programs = [st.scheduler.pack_bundles() for st in states]
        total_cycles = max(len(p) for p in programs)
        per_rank_cycles = [len(p) for p in programs]

        return programs, {
            "ep_degree": ep,
            "num_experts": num_experts,
            "dispatch_mode": dispatch_mode,
            "total_cycles": total_cycles,
            "per_rank_cycles": per_rank_cycles,
            "straggler_imbalance_ratio": float(max(per_rank_cycles) / max(1.0, float(np.mean(per_rank_cycles)))),
            "real_tokens_per_expert": real_counts_per_expert,
            "active_experts": active_experts,
            "skipped_experts": skipped_experts,
        }
