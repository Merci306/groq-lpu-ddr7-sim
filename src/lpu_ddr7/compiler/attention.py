"""FlashAttention-2 / FlashDecoding, GQA, & Speculative Tree-Masked Attention compiler over Paged DDR7 KV-Cache."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple
import numpy as np

from ..config import ChipConfig, DDR7Config, SLICE_MEM0, SLICE_MXM
from ..hardware.ddr7 import DDR7MemorySubsystem
from ..hardware.kv_cache import DDR7PagedKVCache, KVPageDescriptor
from ..isa.bundle import VLIWBundle
from ..quantization import PrecisionMode
from .scheduler import CycleExactScheduler


@dataclass
class FlashAttentionIR:
    """Single-Head Scaled Dot-Product Self-Attention IR with Off-Chip DDR7 KV-Cache."""

    q: np.ndarray
    k_cache: np.ndarray
    v_cache: np.ndarray
    causal: bool = False
    q_start_pos: int = 0
    page_table: Optional[List[int]] = None


@dataclass
class GroupedQueryAttentionIR:
    """
    Multi-Head (MHA) / Grouped-Query (GQA) / Multi-Query (MQA) Attention IR over Paged DDR7 KV-Cache.
    Optionally supports `tree_page_idx` and `node_tree_bitmasks` (`[batch_size]` 8-bit masks) for
    Medusa / EAGLE / SpecInfer Speculative Tree-Masked Parallel Verification!
    """

    q: np.ndarray
    k_cache: np.ndarray
    v_cache: np.ndarray
    causal: bool = False
    q_start_pos: int = 0
    page_table: Optional[List[int]] = None
    tree_page_idx: Optional[int] = None
    node_tree_bitmasks: Optional[List[int]] = None

    @property
    def group_size(self) -> int:
        _, h_q, _ = self.q.shape
        _, h_kv, _ = self.k_cache.shape
        if h_q % h_kv != 0:
            raise ValueError(f"num_q_heads={h_q} must be divisible by num_kv_heads={h_kv}")
        return h_q // h_kv


@dataclass(frozen=True)
class GQAPackedSubgroupSpec:
    """Describes one spatially folded query tile chunk `[rows <= W, head_dim]` sharing a single KV head."""

    subgroup_id: int
    kv_head_idx: int
    num_rows: int
    q_slot_prefix: str
    out_slot_prefix: str
    q_matrix: np.ndarray
    query_positions: List[int]
    row_mapping: List[Tuple[int, int]]
    tree_page_idx: Optional[int] = None
    row_tree_bitmasks: Optional[List[int]] = None


def numpy_attention_reference(ir: FlashAttentionIR) -> np.ndarray:
    """Numerically stable FP64 single-head Scaled Dot-Product Attention reference."""
    batch_rows, head_dim = ir.q.shape
    seq_len, _ = ir.k_cache.shape
    scale = 1.0 / math.sqrt(head_dim)
    scores = (ir.q @ ir.k_cache.T) * scale

    if ir.causal:
        for b in range(batch_rows):
            q_pos = ir.q_start_pos + b
            for s in range(seq_len):
                if s > q_pos:
                    scores[b, s] = -np.inf

    out = np.zeros((batch_rows, head_dim), dtype=np.float64)
    for b in range(batch_rows):
        row_s = scores[b]
        m = float(np.max(row_s))
        if m == -np.inf:
            continue
        probs = np.where(np.isfinite(row_s), np.exp(row_s - m), 0.0)
        probs /= np.sum(probs)
        out[b] = probs @ ir.v_cache
    return out


def numpy_gqa_reference(ir: GroupedQueryAttentionIR, tile_width: int = 8) -> np.ndarray:
    """Numerically stable FP64 MHA/GQA/MQA & Speculative Tree-Masked Attention reference `[B, H_q, D_h]`."""
    batch_size, num_q_heads, head_dim = ir.q.shape
    seq_len, _, _ = ir.k_cache.shape
    g = ir.group_size
    scale = 1.0 / math.sqrt(head_dim)
    out = np.zeros((batch_size, num_q_heads, head_dim), dtype=np.float64)

    for q_h in range(num_q_heads):
        kv_h = q_h // g
        k_mat = ir.k_cache[:, kv_h, :]
        v_mat = ir.v_cache[:, kv_h, :]
        scores = (ir.q[:, q_h, :] @ k_mat.T) * scale

        if ir.tree_page_idx is not None and ir.node_tree_bitmasks is not None:
            tree_base = ir.tree_page_idx * tile_width
            for b in range(batch_size):
                mask_bits = ir.node_tree_bitmasks[b]
                for s in range(seq_len):
                    if s >= tree_base + tile_width:
                        scores[b, s] = -np.inf
                    elif s >= tree_base:
                        col_k = s - tree_base
                        if ((mask_bits >> col_k) & 1) == 0:
                            scores[b, s] = -np.inf
        elif ir.causal:
            for b in range(batch_size):
                q_pos = ir.q_start_pos + b
                for s in range(seq_len):
                    if s > q_pos:
                        scores[b, s] = -np.inf

        for b in range(batch_size):
            row_s = scores[b]
            m = float(np.max(row_s))
            if m == -np.inf:
                continue
            probs = np.where(np.isfinite(row_s), np.exp(row_s - m), 0.0)
            probs /= np.sum(probs)
            out[b, q_h, :] = probs @ v_mat

    return out


class AttentionStreamingCompiler:
    """
    Compiles Single-Head, Multi-Head (MHA), Grouped-Query (GQA), and Speculative Tree-Masked Self-Attention
    over BF16 / FP8_E4M3 / INT8 Paged Off-Chip DDR7 KV-Cache into deterministic VLIW bundles.
    """

    def __init__(self, ddr7_cfg: Optional[DDR7Config] = None, chip_cfg: Optional[ChipConfig] = None):
        self.chip_cfg = chip_cfg or ChipConfig()
        self.ddr7_cfg = ddr7_cfg or DDR7Config()
        self.kv_manager = DDR7PagedKVCache(self.chip_cfg, self.ddr7_cfg)
        self.scheduler = CycleExactScheduler(self.chip_cfg, self.ddr7_cfg)

    def map_kv_cache_to_ddr7(
        self,
        ir: FlashAttentionIR,
        target_ddr7: DDR7MemorySubsystem,
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> List[KVPageDescriptor]:
        return self.kv_manager.populate_kv_cache(
            ir.k_cache,
            ir.v_cache,
            target_ddr7=target_ddr7,
            shadow_ddr7=self.scheduler.shadow_ddr7,
            page_table=ir.page_table,
            precision=precision,
        )

    def map_gqa_kv_cache_to_ddr7(
        self,
        ir: GroupedQueryAttentionIR,
        target_ddr7: DDR7MemorySubsystem,
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> List[List[KVPageDescriptor]]:
        return self.kv_manager.populate_multi_head_kv_cache(
            ir.k_cache,
            ir.v_cache,
            target_ddr7=target_ddr7,
            shadow_ddr7=self.scheduler.shadow_ddr7,
            page_table=ir.page_table,
            precision=precision,
        )

    def build_gqa_subgroups(
        self, ir: GroupedQueryAttentionIR, fold_query_groups: bool = True
    ) -> List[GQAPackedSubgroupSpec]:
        w = self.chip_cfg.tile_width
        batch_size, num_q_heads, _ = ir.q.shape
        _, num_kv_heads, _ = ir.k_cache.shape
        g = ir.group_size
        has_tree = ir.tree_page_idx is not None and ir.node_tree_bitmasks is not None

        subgroups: List[GQAPackedSubgroupSpec] = []
        sg_id = 0

        if fold_query_groups:
            for kv_h in range(num_kv_heads):
                rows_q = []
                rows_pos = []
                rows_masks: List[int] = []
                rows_map: List[Tuple[int, int]] = []
                for b in range(batch_size):
                    for g_off in range(g):
                        q_h = kv_h * g + g_off
                        rows_q.append(ir.q[b, q_h, :])
                        rows_pos.append(ir.q_start_pos + b)
                        if has_tree:
                            rows_masks.append(int(ir.node_tree_bitmasks[b]))
                        rows_map.append((b, q_h))

                for start in range(0, len(rows_q), w):
                    end = min(start + w, len(rows_q))
                    subgroups.append(
                        GQAPackedSubgroupSpec(
                            subgroup_id=sg_id,
                            kv_head_idx=kv_h,
                            num_rows=end - start,
                            q_slot_prefix=f"Q_SG{sg_id}",
                            out_slot_prefix=f"ATTN_OUT_SG{sg_id}",
                            q_matrix=np.stack(rows_q[start:end], axis=0),
                            query_positions=rows_pos[start:end],
                            row_mapping=rows_map[start:end],
                            tree_page_idx=ir.tree_page_idx if has_tree else None,
                            row_tree_bitmasks=rows_masks[start:end] if has_tree else None,
                        )
                    )
                    sg_id += 1
        else:
            for q_h in range(num_q_heads):
                kv_h = q_h // g
                for start in range(0, batch_size, w):
                    end = min(start + w, batch_size)
                    subgroups.append(
                        GQAPackedSubgroupSpec(
                            subgroup_id=sg_id,
                            kv_head_idx=kv_h,
                            num_rows=end - start,
                            q_slot_prefix=f"Q_SG{sg_id}",
                            out_slot_prefix=f"ATTN_OUT_SG{sg_id}",
                            q_matrix=ir.q[start:end, q_h, :],
                            query_positions=[ir.q_start_pos + b for b in range(start, end)],
                            row_mapping=[(b, q_h) for b in range(start, end)],
                            tree_page_idx=ir.tree_page_idx if has_tree else None,
                            row_tree_bitmasks=[int(ir.node_tree_bitmasks[b]) for b in range(start, end)] if has_tree else None,
                        )
                    )
                    sg_id += 1

        return subgroups

    def compile_attention(
        self, ir: FlashAttentionIR, pages: List[KVPageDescriptor], opt_level: int = 2
    ) -> List[VLIWBundle]:
        batch_rows, _ = ir.q.shape
        sg = GQAPackedSubgroupSpec(
            subgroup_id=0,
            kv_head_idx=0,
            num_rows=batch_rows,
            q_slot_prefix="Q",
            out_slot_prefix="ATTN_OUT",
            q_matrix=ir.q,
            query_positions=[ir.q_start_pos + b for b in range(batch_rows)],
            row_mapping=[(b, 0) for b in range(batch_rows)],
        )
        return self._compile_subgroups(
            subgroups=[sg],
            per_head_pages=[pages],
            head_dim=ir.q.shape[1],
            causal=ir.causal,
            opt_level=opt_level,
        )

    def compile_gqa(
        self,
        ir: GroupedQueryAttentionIR,
        per_head_pages: List[List[KVPageDescriptor]],
        subgroups: List[GQAPackedSubgroupSpec],
        opt_level: int = 2,
    ) -> List[VLIWBundle]:
        return self._compile_subgroups(
            subgroups=subgroups,
            per_head_pages=per_head_pages,
            head_dim=ir.q.shape[2],
            causal=ir.causal,
            opt_level=opt_level,
        )

    def _compile_subgroups(
        self,
        subgroups: List[GQAPackedSubgroupSpec],
        per_head_pages: List[List[KVPageDescriptor]],
        head_dim: int,
        causal: bool,
        opt_level: int,
    ) -> List[VLIWBundle]:
        self.scheduler.reset()
        w = self.chip_cfg.tile_width
        if head_dim % w != 0:
            raise ValueError(f"head_dim={head_dim} must be divisible by tile_width={w}")

        d_tiles = head_dim // w
        scale = 1.0 / math.sqrt(head_dim)

        ping_pong_slots = ["KV_PING", "KV_PONG"]
        slot_min_next_arrival = {"KV_PING": 0, "KV_PONG": 0}
        slot_earliest_issue = {"KV_PING": 0, "KV_PONG": 0}
        mxm_bank_free_for_iw = {0: 0, 1: 0}
        ddr7_min_flight = self.ddr7_cfg.t_rcd + self.ddr7_cfg.t_cl + self.ddr7_cfg.t_phy

        dma_seq_idx = 0
        compute_mxm_cursor = 0
        score_vreg_free_cycle = 0
        alpha_state_free_cycle = 0
        prob_mem1_free_for_write = 0
        prev_subgroup_norm_done = 0
        dist_mem0_to_mxm = SLICE_MXM - SLICE_MEM0

        for sg in subgroups:
            pages = per_head_pages[sg.kv_head_idx]
            batch_rows = sg.num_rows
            last_page_pv_done = prev_subgroup_norm_done

            for p_idx, page in enumerate(pages):
                kv_base_pos = p_idx * w

                qk_vxm_done = 0
                for d_idx, k_tid in enumerate(page.k_tile_ids):
                    if opt_level == 0:
                        sram_slot = "KV_PING"
                        w_bank = 0
                        dma_issue_lb = compute_mxm_cursor
                        dma_arr_lb = compute_mxm_cursor
                    else:
                        sram_slot = ping_pong_slots[dma_seq_idx % 2]
                        w_bank = dma_seq_idx % 2
                        dma_issue_lb = slot_earliest_issue[sram_slot]
                        dma_arr_lb = slot_min_next_arrival[sram_slot]
                    dma_seq_idx += 1

                    sram_ready = self.scheduler.schedule_dma_prefetch(dma_issue_lb, dma_arr_lb, k_tid, sram_slot)
                    k_dq_scale = page.k_scales[d_idx]
                    iw_earliest = max(sram_ready, mxm_bank_free_for_iw[w_bank])
                    if opt_level == 0:
                        iw_earliest = max(iw_earliest, compute_mxm_cursor)

                    last_sram_read, mxm_w_ready = self.scheduler.schedule_install_weights(
                        iw_earliest,
                        sram_slot,
                        k_tid,
                        w_bank,
                        transpose_via_sxm=True,
                        dequant_scale=k_dq_scale,
                    )
                    slot_min_next_arrival[sram_slot] = last_sram_read + 1
                    slot_earliest_issue[sram_slot] = max(0, last_sram_read - ddr7_min_flight)

                    min_mem_for_vreg = max(0, score_vreg_free_cycle - dist_mem0_to_mxm - self.chip_cfg.mxm_latency)
                    matvec_start = max(mxm_w_ready, compute_mxm_cursor, min_mem_for_vreg)

                    qk_vxm_done = self.scheduler.schedule_matvec_acc(
                        earliest_cycle=matvec_start,
                        act_bank="MEM0",
                        act_slot=f"{sg.q_slot_prefix}_{d_idx}",
                        batch_rows=batch_rows,
                        w_bank=w_bank,
                        vreg_base=0,
                        clear_acc=(d_idx == 0),
                        emit_to_mem1_slot=None,
                    )
                    mxm_bank_free_for_iw[w_bank] = matvec_start + dist_mem0_to_mxm + batch_rows
                    compute_mxm_cursor = matvec_start + batch_rows
                    if opt_level == 0:
                        compute_mxm_cursor = qk_vxm_done

                # Apply speculative token-tree bitmask ONLY on the draft tree KV page (`p_idx == sg.tree_page_idx`)
                page_tree_masks: Optional[List[Optional[int]]] = None
                if sg.tree_page_idx is not None and sg.row_tree_bitmasks is not None:
                    if p_idx == sg.tree_page_idx:
                        page_tree_masks = [int(m) for m in sg.row_tree_bitmasks]
                    elif p_idx > sg.tree_page_idx:
                        page_tree_masks = [0 for _ in range(batch_rows)]

                softmax_vxm_lb = max(qk_vxm_done, alpha_state_free_cycle, prev_subgroup_norm_done)
                softmax_vxm_done, prob_ready_c = self.scheduler.schedule_online_softmax_to_mem1(
                    earliest_vxm_cycle=softmax_vxm_lb,
                    min_mem1_write_cycle=prob_mem1_free_for_write,
                    batch_rows=batch_rows,
                    score_vreg_base=0,
                    dst_mem1_slot="PROB",
                    scale=scale,
                    clear_state=(p_idx == 0),
                    causal=(causal and sg.tree_page_idx is None),
                    q_start_pos=0,
                    kv_base_pos=kv_base_pos,
                    query_positions=sg.query_positions,
                    query_tree_bitmasks=page_tree_masks,
                )
                score_vreg_free_cycle = softmax_vxm_done
                if opt_level == 0:
                    compute_mxm_cursor = max(compute_mxm_cursor, prob_ready_c)

                page_last_prob_read = prob_ready_c
                page_pv_vxm_done = prob_ready_c
                for d_idx, v_tid in enumerate(page.v_tile_ids):
                    if opt_level == 0:
                        sram_slot = "KV_PING"
                        w_bank = 0
                        dma_issue_lb = compute_mxm_cursor
                        dma_arr_lb = compute_mxm_cursor
                    else:
                        sram_slot = ping_pong_slots[dma_seq_idx % 2]
                        w_bank = dma_seq_idx % 2
                        dma_issue_lb = slot_earliest_issue[sram_slot]
                        dma_arr_lb = slot_min_next_arrival[sram_slot]
                    dma_seq_idx += 1

                    sram_ready = self.scheduler.schedule_dma_prefetch(dma_issue_lb, dma_arr_lb, v_tid, sram_slot)
                    v_dq_scale = page.v_scales[d_idx]
                    iw_earliest = max(sram_ready, mxm_bank_free_for_iw[w_bank])
                    if opt_level == 0:
                        iw_earliest = max(iw_earliest, compute_mxm_cursor)

                    last_sram_read, mxm_w_ready = self.scheduler.schedule_install_weights(
                        iw_earliest,
                        sram_slot,
                        v_tid,
                        w_bank,
                        transpose_via_sxm=False,
                        dequant_scale=v_dq_scale,
                    )
                    slot_min_next_arrival[sram_slot] = last_sram_read + 1
                    slot_earliest_issue[sram_slot] = max(0, last_sram_read - ddr7_min_flight)

                    pv_start = max(mxm_w_ready, prob_ready_c, compute_mxm_cursor)
                    out_vreg_base = 16 + d_idx * w
                    last_m1_r, last_mxm_c, pv_done = self.scheduler.schedule_pv_online_acc(
                        earliest_cycle=pv_start,
                        prob_mem1_slot="PROB",
                        batch_rows=batch_rows,
                        w_bank=w_bank,
                        out_vreg_base=out_vreg_base,
                        clear_out=(p_idx == 0),
                    )
                    page_last_prob_read = max(page_last_prob_read, last_m1_r)
                    page_pv_vxm_done = max(page_pv_vxm_done, pv_done)
                    mxm_bank_free_for_iw[w_bank] = last_mxm_c + 1
                    compute_mxm_cursor = pv_start + batch_rows
                    if opt_level == 0:
                        compute_mxm_cursor = pv_done

                prob_mem1_free_for_write = page_last_prob_read + 1
                alpha_state_free_cycle = page_pv_vxm_done
                last_page_pv_done = page_pv_vxm_done

            norm_cursor = last_page_pv_done
            for d_idx in range(d_tiles):
                out_vreg_base = 16 + d_idx * w
                norm_cursor = self.scheduler.schedule_online_norm_to_mem1(
                    earliest_cycle=norm_cursor,
                    batch_rows=batch_rows,
                    out_vreg_base=out_vreg_base,
                    dst_mem1_slot=f"{sg.out_slot_prefix}_{d_idx}",
                )
            prev_subgroup_norm_done = norm_cursor
            if opt_level == 0:
                compute_mxm_cursor = max(compute_mxm_cursor, norm_cursor)

        return self.scheduler.pack_bundles()
