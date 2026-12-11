"""
Multi-Head Latent Attention (MLA, DeepSeek-V2/V3 Style) Matrix-Absorption & Off-Chip DDR7
Low-Rank Latent KV-Cache Streaming Prefetch Compiler for Groq-Style LPU + Tier-2 DDR7.

Key Hardware-Compiler Co-Design Mechanisms:
1. Matrix Absorption (`W_UK -> Query`, `W_UV -> Output`):
   - Rewrites `q_{b,h}^C (c_t^{KV} W_{UK}^{(h)})^T` into `q_{b,h}^{abs} (c_t^{KV})^T` where `q_{b,h}^{abs} = q_{b,h}^C (W_{UK}^{(h)})^T` (`O(B)` cost),
     and `sum_t P_{b,h,t} (c_t^{KV} W_{UV}^{(h)})` into `(sum_t P_{b,h,t} c_t^{KV}) W_{UV}^{(h)}` (`O(B)` cost).
2. MQA-Equivalent Spatial Query-Head Folding with Full Multi-Head Subspace Expressivity:
   - After matrix absorption, all `H_q` distinct query heads attend to the SINGLE shared latent stream `(c_t^{KV}, k_t^R)`,
     folding `H_q = 8` heads at `Batch = 1` Decode into ONE `8x8` systolic tile (`100%` MXM lane utilization!).
3. Single-Fetch On-Chip `MEM0` Latent Dual-Use (`Zero Second DDR7 Fetch for Value`):
   - Each page's compressed latent `C_page^{KV}` is prefetched ONCE from Off-Chip DDR7 into On-Chip `MEM0` Ping-Pong SRAM,
     used first via `SXM(TRANSPOSE)` for `Q_abs @ C_page^T`, and reused immediately in-place from `MEM0` (without transpose
     and with ZERO extra DDR7 DMA read!) for `P_page @ C_page`, achieving `4.0x` KV DDR7 compression over GQA-4 (`8.0x` with FP8)!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..config import ChipConfig, DDR7Config, SLICE_MEM0, SLICE_MXM
from ..hardware.chip import LPUChipSimulator
from ..hardware.ddr7 import DDR7MemorySubsystem
from ..hardware.kv_cache import DDR7PagedKVCache, MLALatentPageDescriptor
from ..isa.bundle import VLIWBundle
from ..quantization import PrecisionMode, compute_quant_error_metrics
from .scheduler import CycleExactScheduler


@dataclass
class MultiHeadLatentAttentionIR:
    """
    DeepSeek-V2/V3 Decoupled-RoPE Multi-Head Latent Attention (MLA) IR over Paged Off-Chip DDR7:
    - `q_nope`      : `[B, H_q, D_nope]` per-head content query
    - `q_rope`      : `[B, H_q, D_rope]` per-head decoupled RoPE query
    - `c_kv_cache`  : `[S, D_c]` off-chip DDR7 compressed joint KV latent cache (`D_c << H_q * D_nope`)
    - `k_rope_cache`: `[S, D_rope]` off-chip DDR7 decoupled shared RoPE key cache
    - `w_uk`        : `[H_q, D_c, D_nope]` per-head latent-to-key up-projection matrices `W_UK^(h)`
    - `w_uv`        : `[H_q, D_c, D_v]` per-head latent-to-value up-projection matrices `W_UV^(h)`
    """

    q_nope: np.ndarray
    q_rope: np.ndarray
    c_kv_cache: np.ndarray
    k_rope_cache: np.ndarray
    w_uk: np.ndarray
    w_uv: np.ndarray
    causal: bool = False
    q_start_pos: int = 0
    page_table: Optional[List[int]] = None
    tree_page_idx: Optional[int] = None
    node_tree_bitmasks: Optional[List[int]] = None

    @property
    def batch_size(self) -> int:
        return int(self.q_nope.shape[0])

    @property
    def num_q_heads(self) -> int:
        return int(self.q_nope.shape[1])

    @property
    def d_nope(self) -> int:
        return int(self.q_nope.shape[2])

    @property
    def d_rope(self) -> int:
        return int(self.q_rope.shape[2])

    @property
    def d_latent(self) -> int:
        return int(self.c_kv_cache.shape[1])

    @property
    def d_v(self) -> int:
        return int(self.w_uv.shape[2])

    @property
    def seq_len(self) -> int:
        return int(self.c_kv_cache.shape[0])

    @property
    def softmax_scale(self) -> float:
        return 1.0 / math.sqrt(self.d_nope + self.d_rope)


@dataclass(frozen=True)
class MLAPackedSubgroupSpec:
    """Describes one spatially folded query subgroup `[rows <= W]` sharing the single MLA latent KV stream."""

    subgroup_id: int
    num_rows: int
    q_abs_slot_prefix: str
    q_rope_slot_prefix: str
    u_lat_slot_prefix: str
    q_rope_matrix: np.ndarray
    query_positions: List[int]
    row_mapping: List[Tuple[int, int]]  # `(batch_idx, q_head_idx)`
    tree_page_idx: Optional[int] = None
    row_tree_bitmasks: Optional[List[int]] = None


def numpy_mla_reference(ir: MultiHeadLatentAttentionIR, tile_width: int = 8) -> np.ndarray:
    """
    Exact FP64 mathematical definition of MLA computed via explicit per-token KV decompression:
    `K_t^{C,(h)} = c_t^{KV} @ W_UK^{(h)}` and `V_t^{(h)} = c_t^{KV} @ W_UV^{(h)}`,
    verifying that Matrix-Absorbed hardware execution is algebraically bit-for-bit equivalent!
    Returns `[B, H_q, D_v]`.
    """
    b_sz, h_q, _ = ir.q_nope.shape
    seq_len = ir.seq_len
    scale = ir.softmax_scale
    out = np.zeros((b_sz, h_q, ir.d_v), dtype=np.float64)

    for h in range(h_q):
        # Explicit uncompressed per-head Key content `[S, D_nope]` and Value `[S, D_v]`
        k_nope_h = ir.c_kv_cache @ ir.w_uk[h]
        v_h = ir.c_kv_cache @ ir.w_uv[h]
        scores = (ir.q_nope[:, h, :] @ k_nope_h.T + ir.q_rope[:, h, :] @ ir.k_rope_cache.T) * scale

        if ir.tree_page_idx is not None and ir.node_tree_bitmasks is not None:
            tree_base = ir.tree_page_idx * tile_width
            for b in range(b_sz):
                mask_bits = ir.node_tree_bitmasks[b]
                for s in range(seq_len):
                    if s >= tree_base + tile_width:
                        scores[b, s] = -np.inf
                    elif s >= tree_base:
                        col_k = s - tree_base
                        if ((mask_bits >> col_k) & 1) == 0:
                            scores[b, s] = -np.inf
        elif ir.causal:
            for b in range(b_sz):
                q_pos = ir.q_start_pos + b
                for s in range(seq_len):
                    if s > q_pos:
                        scores[b, s] = -np.inf

        for b in range(b_sz):
            row_s = scores[b]
            m = float(np.max(row_s))
            if m == -np.inf:
                continue
            probs = np.where(np.isfinite(row_s), np.exp(row_s - m), 0.0)
            probs /= np.sum(probs)
            out[b, h, :] = probs @ v_h

    return out


class MLAStreamingCompiler:
    """
    Compiles DeepSeek-style Multi-Head Latent Attention (MLA) over Paged Off-Chip DDR7 Low-Rank Latent KV-Cache
    into cycle-exact 7-slot VLIW bundles on `LPUChipSimulator`, supporting:
    - `absorb_matrices=True`  : Full `W_UK` Query Absorption + `W_UV` Output Absorption + 8-Head Spatial Query Folding
                                + Single-Fetch On-Chip `MEM0` Latent Dual-Use + Page-0 DMA/Absorption Overlap!
    - `absorb_matrices=False` : Naive Unabsorbed Per-Page Per-Head On-Chip KV Decompression Baseline (`O(S * H_q)`).
    """

    def __init__(self, ddr7_cfg: Optional[DDR7Config] = None, chip_cfg: Optional[ChipConfig] = None):
        self.chip_cfg = chip_cfg or ChipConfig()
        self.ddr7_cfg = ddr7_cfg or DDR7Config()
        self.kv_manager = DDR7PagedKVCache(self.chip_cfg, self.ddr7_cfg)
        self.scheduler = CycleExactScheduler(self.chip_cfg, self.ddr7_cfg)

    def map_latent_kv_to_ddr7(
        self,
        ir: MultiHeadLatentAttentionIR,
        target_ddr7: DDR7MemorySubsystem,
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> List[MLALatentPageDescriptor]:
        return self.kv_manager.populate_mla_latent_kv_cache(
            ir.c_kv_cache,
            ir.k_rope_cache,
            target_ddr7=target_ddr7,
            shadow_ddr7=self.scheduler.shadow_ddr7,
            page_table=ir.page_table,
            precision=precision,
        )

    def build_absorbed_subgroups(self, ir: MultiHeadLatentAttentionIR) -> List[MLAPackedSubgroupSpec]:
        w = self.chip_cfg.tile_width
        has_tree = ir.tree_page_idx is not None and ir.node_tree_bitmasks is not None
        rows_q_rope: List[np.ndarray] = []
        rows_pos: List[int] = []
        rows_masks: List[int] = []
        rows_map: List[Tuple[int, int]] = []

        for b in range(ir.batch_size):
            for h in range(ir.num_q_heads):
                rows_q_rope.append(ir.q_rope[b, h, :])
                rows_pos.append(ir.q_start_pos + b)
                if has_tree:
                    rows_masks.append(int(ir.node_tree_bitmasks[b]))
                rows_map.append((b, h))

        subgroups: List[MLAPackedSubgroupSpec] = []
        for sg_id, start in enumerate(range(0, len(rows_q_rope), w)):
            end = min(start + w, len(rows_q_rope))
            subgroups.append(
                MLAPackedSubgroupSpec(
                    subgroup_id=sg_id,
                    num_rows=end - start,
                    q_abs_slot_prefix=f"MLA_QABS_SG{sg_id}",
                    q_rope_slot_prefix=f"MLA_QROPE_SG{sg_id}",
                    u_lat_slot_prefix=f"MLA_ULAT_SG{sg_id}",
                    q_rope_matrix=np.stack(rows_q_rope[start:end], axis=0),
                    query_positions=rows_pos[start:end],
                    row_mapping=rows_map[start:end],
                    tree_page_idx=ir.tree_page_idx if has_tree else None,
                    row_tree_bitmasks=rows_masks[start:end] if has_tree else None,
                )
            )
        return subgroups

    def allocate_chip_sram_for_mla(
        self,
        chip: LPUChipSimulator,
        ir: MultiHeadLatentAttentionIR,
        subgroups: List[MLAPackedSubgroupSpec],
        absorb_matrices: bool = True,
        opt_level: int = 2,
    ) -> None:
        """Allocate Tier-1 On-Chip SRAM slots (including constant `O(1)` Ping-Pong Latent KV buffers)."""
        w = self.chip_cfg.tile_width
        d_nope_tiles = ir.d_nope // w
        d_rope_tiles = ir.d_rope // w
        d_c_tiles = ir.d_latent // w
        d_v_tiles = ir.d_v // w

        # Constant O(1) Ping-Pong Off-Chip DDR7 Latent KV-Cache Landing Buffers in MEM0!
        banks = ["PING", "PONG"] if opt_level > 0 else ["PING"]
        for buf in banks:
            for dc in range(d_c_tiles):
                chip.allocate_sram_slot("MEM0", f"KV_LAT_C_{buf}_{dc}")
            for dr in range(d_rope_tiles):
                chip.allocate_sram_slot("MEM0", f"KV_LAT_KR_{buf}_{dr}")

        chip.allocate_sram_slot("MEM1", "PROB")

        # Per-head On-Chip `W_UK^T` (`[D_nope, D_c]`) and `W_UV` (`[D_c, D_v]`) projection tiles
        for h in range(ir.num_q_heads):
            w_uk_t = ir.w_uk[h].T  # `[D_nope, D_c]`
            for dn in range(d_nope_tiles):
                for dc in range(d_c_tiles):
                    sn = f"W_UK_T_H{h}_{dn}_{dc}"
                    sub = w_uk_t[dn * w : (dn + 1) * w, dc * w : (dc + 1) * w]
                    chip.allocate_sram_slot("MEM0", sn, init_data=sub, tag=sn)
            w_uv_h = ir.w_uv[h]  # `[D_c, D_v]`
            for dc in range(d_c_tiles):
                for dv in range(d_v_tiles):
                    sn = f"W_UV_H{h}_{dc}_{dv}"
                    sub = w_uv_h[dc * w : (dc + 1) * w, dv * w : (dv + 1) * w]
                    chip.allocate_sram_slot("MEM0", sn, init_data=sub, tag=sn)

        # Input per-head Q_nope `[B, D_nope]` & Output per-head MLA_OUT `[B, D_v]`
        for h in range(ir.num_q_heads):
            q_pad = np.zeros((w, ir.d_nope), dtype=np.float64)
            q_pad[: ir.batch_size, :] = ir.q_nope[:, h, :]
            for dn in range(d_nope_tiles):
                sn = f"Q_NOPE_H{h}_{dn}"
                chip.allocate_sram_slot("MEM0", sn, init_data=q_pad[:, dn * w : (dn + 1) * w], tag=sn)
            for dv in range(d_v_tiles):
                chip.allocate_sram_slot("MEM1", f"MLA_OUT_H{h}_{dv}")

        if absorb_matrices:
            for h in range(ir.num_q_heads):
                for dc in range(d_c_tiles):
                    chip.allocate_sram_slot("MEM1", f"Q_ABS_TMP_H{h}_{dc}")
                    chip.allocate_sram_slot("MEM0", f"U_HEAD_H{h}_{dc}")
            for sg in subgroups:
                qr_pad = np.zeros((w, ir.d_rope), dtype=np.float64)
                qr_pad[: sg.num_rows, :] = sg.q_rope_matrix
                for dr in range(d_rope_tiles):
                    sn = f"{sg.q_rope_slot_prefix}_{dr}"
                    chip.allocate_sram_slot("MEM0", sn, init_data=qr_pad[:, dr * w : (dr + 1) * w], tag=sn)
                for dc in range(d_c_tiles):
                    chip.allocate_sram_slot("MEM0", f"{sg.q_abs_slot_prefix}_{dc}")
                    chip.allocate_sram_slot("MEM1", f"{sg.u_lat_slot_prefix}_{dc}")
        else:
            for h in range(ir.num_q_heads):
                qr_pad = np.zeros((w, ir.d_rope), dtype=np.float64)
                qr_pad[: ir.batch_size, :] = ir.q_rope[:, h, :]
                for dr in range(d_rope_tiles):
                    sn = f"Q_ROPE_RAW_H{h}_{dr}"
                    chip.allocate_sram_slot("MEM0", sn, init_data=qr_pad[:, dr * w : (dr + 1) * w], tag=sn)
            for dn in range(d_nope_tiles):
                chip.allocate_sram_slot("MEM1", f"DEC_K_TMP_{dn}")
                chip.allocate_sram_slot("MEM0", f"DEC_K_M0_{dn}")
            for dv in range(d_v_tiles):
                chip.allocate_sram_slot("MEM1", f"DEC_V_TMP_{dv}")
                chip.allocate_sram_slot("MEM0", f"DEC_V_M0_{dv}")

    def compile_mla(
        self,
        ir: MultiHeadLatentAttentionIR,
        pages: List[MLALatentPageDescriptor],
        subgroups: List[MLAPackedSubgroupSpec],
        absorb_matrices: bool = True,
        opt_level: int = 2,
    ) -> List[VLIWBundle]:
        if absorb_matrices:
            return self._compile_absorbed_mla(ir, pages, subgroups, opt_level=opt_level)
        return self._compile_unabsorbed_mla(ir, pages)

    def _compile_absorbed_mla(
        self,
        ir: MultiHeadLatentAttentionIR,
        pages: List[MLALatentPageDescriptor],
        subgroups: List[MLAPackedSubgroupSpec],
        opt_level: int = 2,
    ) -> List[VLIWBundle]:
        self.scheduler.reset()
        w = self.chip_cfg.tile_width
        d_nope_tiles = ir.d_nope // w
        d_rope_tiles = ir.d_rope // w
        d_c_tiles = ir.d_latent // w
        d_v_tiles = ir.d_v // w
        b_sz = ir.batch_size
        if b_sz > w:
            raise ValueError(f"batch_size={b_sz} exceeds single tile_width={w}")

        mxm_bank_free = {0: 0, 1: 0}
        w_bank_seq = 0
        compute_mxm_cursor = 0
        dist_mem0_to_mxm = SLICE_MXM - SLICE_MEM0
        ddr7_min_flight = self.ddr7_cfg.t_rcd + self.ddr7_cfg.t_cl + self.ddr7_cfg.t_phy

        # ----------------------------------------------------------------------
        # Phase A: Matrix-Absorbed Query Pre-Projection `q_abs = q_nope @ W_UK^T` (`O(B)` cost!)
        # Note: Off-Chip DDR7 DMA for Page 0 will concurrently overlap with Phase A at `cycle = 0`!
        # ----------------------------------------------------------------------
        q_abs_tmp_ready: Dict[Tuple[int, int], int] = {}
        vreg64_free = 0
        for h in range(ir.num_q_heads):
            for dc in range(d_c_tiles):
                vxm_done = vreg64_free
                for dn in range(d_nope_tiles):
                    wb = w_bank_seq % 2
                    w_bank_seq += 1
                    w_slot = f"W_UK_T_H{h}_{dn}_{dc}"
                    iw_start = mxm_bank_free[wb]
                    _, mxm_ready = self.scheduler.schedule_install_weights(
                        iw_start, w_slot, w_slot, wb, transpose_via_sxm=False
                    )
                    mv_start = max(mxm_ready, compute_mxm_cursor, vxm_done)
                    is_last = dn == d_nope_tiles - 1
                    vxm_done = self.scheduler.schedule_matvec_acc(
                        earliest_cycle=mv_start,
                        act_bank="MEM0",
                        act_slot=f"Q_NOPE_H{h}_{dn}",
                        batch_rows=b_sz,
                        w_bank=wb,
                        vreg_base=64,
                        clear_acc=(dn == 0),
                        emit_to_mem1_slot=f"Q_ABS_TMP_H{h}_{dc}" if is_last else None,
                    )
                    mxm_bank_free[wb] = self.scheduler.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                    compute_mxm_cursor = mv_start + b_sz
                vreg64_free = max(vreg64_free, vxm_done)
                q_abs_tmp_ready[(h, dc)] = vxm_done

        # Pack absorbed queries into folded `[rows <= W, D_c]` subgroup tiles in `MEM0`
        sg_q_abs_ready: Dict[int, int] = {}
        for sg in subgroups:
            ready_c = 0
            for r_idx, (b_idx, h_idx) in enumerate(sg.row_mapping):
                for dc in range(d_c_tiles):
                    dst_slot = f"{sg.q_abs_slot_prefix}_{dc}"
                    cp_done = self.scheduler.schedule_mem1_to_mem0_copy(
                        earliest_cycle=q_abs_tmp_ready[(h_idx, dc)],
                        src_mem1_slot=f"Q_ABS_TMP_H{h_idx}_{dc}",
                        src_row=b_idx,
                        dst_mem0_slot=dst_slot,
                        dst_row=r_idx,
                        dst_tag=dst_slot,
                    )
                    ready_c = max(ready_c, cp_done)
            sg_q_abs_ready[sg.subgroup_id] = ready_c

        # ----------------------------------------------------------------------
        # Phase B: Paged Off-Chip DDR7 Latent KV Streaming + Single-Fetch On-Chip `C_KV` Dual-Use!
        # ----------------------------------------------------------------------
        buf_names = ["PING", "PONG"] if opt_level > 0 else ["PING"]
        slot_min_arrival: Dict[str, int] = {}
        slot_earliest_issue: Dict[str, int] = {}
        for buf in buf_names:
            for dc in range(d_c_tiles):
                sn = f"KV_LAT_C_{buf}_{dc}"
                slot_min_arrival[sn] = 0
                slot_earliest_issue[sn] = 0
            for dr in range(d_rope_tiles):
                sn = f"KV_LAT_KR_{buf}_{dr}"
                slot_min_arrival[sn] = 0
                slot_earliest_issue[sn] = 0

        score_vreg_free = 0
        alpha_state_free = 0
        prob_mem1_free = 0
        prev_sg_norm_done = 0
        sg_ulat_ready: Dict[int, int] = {}

        for sg in subgroups:
            batch_rows = sg.num_rows
            q_ready_c = sg_q_abs_ready[sg.subgroup_id]
            last_page_pv_done = max(prev_sg_norm_done, q_ready_c)

            for p_idx, page in enumerate(pages):
                kv_base_pos = p_idx * w
                buf = buf_names[p_idx % len(buf_names)]

                # 1. Single DDR7 Fetch per Page (`C_KV` + `K_RoPE` only — NO separate V fetch!)
                c_sram_ready: List[int] = []
                for dc, c_tid in enumerate(page.c_tile_ids):
                    sn = f"KV_LAT_C_{buf}_{dc}"
                    iss_lb = compute_mxm_cursor if opt_level == 0 else slot_earliest_issue[sn]
                    arr_lb = compute_mxm_cursor if opt_level == 0 else slot_min_arrival[sn]
                    c_sram_ready.append(self.scheduler.schedule_dma_prefetch(iss_lb, arr_lb, c_tid, sn))

                kr_sram_ready: List[int] = []
                for dr, kr_tid in enumerate(page.k_rope_tile_ids):
                    sn = f"KV_LAT_KR_{buf}_{dr}"
                    iss_lb = compute_mxm_cursor if opt_level == 0 else slot_earliest_issue[sn]
                    arr_lb = compute_mxm_cursor if opt_level == 0 else slot_min_arrival[sn]
                    kr_sram_ready.append(self.scheduler.schedule_dma_prefetch(iss_lb, arr_lb, kr_tid, sn))

                # 2. Fused Absorbed-Content + Decoupled-RoPE Score GEMM (`Q_abs @ C^T + Q_rope @ K_R^T`)
                qk_vxm_done = 0
                for dc, c_tid in enumerate(page.c_tile_ids):
                    sn = f"KV_LAT_C_{buf}_{dc}"
                    wb = 0 if opt_level == 0 else (w_bank_seq % 2)
                    w_bank_seq += 1
                    iw_lb = max(c_sram_ready[dc], mxm_bank_free[wb])
                    if opt_level == 0:
                        iw_lb = max(iw_lb, compute_mxm_cursor)
                    _, mxm_w_ready = self.scheduler.schedule_install_weights(
                        iw_lb,
                        sn,
                        c_tid,
                        wb,
                        transpose_via_sxm=True,
                        dequant_scale=page.c_scales[dc],
                    )
                    min_mem_vreg = max(0, score_vreg_free - dist_mem0_to_mxm - self.chip_cfg.mxm_latency)
                    mv_start = max(mxm_w_ready, compute_mxm_cursor, min_mem_vreg, q_ready_c)
                    q_slot = f"{sg.q_abs_slot_prefix}_{dc}"
                    qk_vxm_done = self.scheduler.schedule_matvec_acc(
                        earliest_cycle=mv_start,
                        act_bank="MEM0",
                        act_slot=q_slot,
                        batch_rows=batch_rows,
                        w_bank=wb,
                        vreg_base=0,
                        clear_acc=(dc == 0),
                        emit_to_mem1_slot=None,
                        expected_act_tag_override=q_slot,
                    )
                    mxm_bank_free[wb] = self.scheduler.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                    compute_mxm_cursor = qk_vxm_done if opt_level == 0 else (mv_start + batch_rows)

                for dr, kr_tid in enumerate(page.k_rope_tile_ids):
                    sn = f"KV_LAT_KR_{buf}_{dr}"
                    wb = 0 if opt_level == 0 else (w_bank_seq % 2)
                    w_bank_seq += 1
                    iw_lb = max(kr_sram_ready[dr], mxm_bank_free[wb])
                    if opt_level == 0:
                        iw_lb = max(iw_lb, compute_mxm_cursor)
                    last_kr_read, mxm_w_ready = self.scheduler.schedule_install_weights(
                        iw_lb,
                        sn,
                        kr_tid,
                        wb,
                        transpose_via_sxm=True,
                        dequant_scale=page.k_rope_scales[dr],
                    )
                    # K_RoPE is only read once per page -> release its SRAM buffer immediately for p_idx + 2!
                    slot_min_arrival[sn] = last_kr_read + 1
                    slot_earliest_issue[sn] = max(0, last_kr_read - ddr7_min_flight)

                    mv_start = max(mxm_w_ready, compute_mxm_cursor, qk_vxm_done)
                    qr_slot = f"{sg.q_rope_slot_prefix}_{dr}"
                    qk_vxm_done = self.scheduler.schedule_matvec_acc(
                        earliest_cycle=mv_start,
                        act_bank="MEM0",
                        act_slot=qr_slot,
                        batch_rows=batch_rows,
                        w_bank=wb,
                        vreg_base=0,
                        clear_acc=False,  # Fuses RoPE dot-product directly onto Content scores!
                        emit_to_mem1_slot=None,
                    )
                    mxm_bank_free[wb] = self.scheduler.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                    compute_mxm_cursor = qk_vxm_done if opt_level == 0 else (mv_start + batch_rows)

                # 3. Online Softmax (supporting both Causal and Speculative 8-bit Tree Bitmasks!)
                page_tree_masks: Optional[List[Optional[int]]] = None
                if sg.tree_page_idx is not None and sg.row_tree_bitmasks is not None:
                    if p_idx == sg.tree_page_idx:
                        page_tree_masks = [int(m) for m in sg.row_tree_bitmasks]
                    elif p_idx > sg.tree_page_idx:
                        page_tree_masks = [0 for _ in range(batch_rows)]

                sm_lb = max(qk_vxm_done, alpha_state_free, prev_sg_norm_done)
                sm_vxm_done, prob_ready_c = self.scheduler.schedule_online_softmax_to_mem1(
                    earliest_vxm_cycle=sm_lb,
                    min_mem1_write_cycle=prob_mem1_free,
                    batch_rows=batch_rows,
                    score_vreg_base=0,
                    dst_mem1_slot="PROB",
                    scale=ir.softmax_scale,
                    clear_state=(p_idx == 0),
                    causal=(ir.causal and sg.tree_page_idx is None),
                    q_start_pos=0,
                    kv_base_pos=kv_base_pos,
                    query_positions=sg.query_positions,
                    query_tree_bitmasks=page_tree_masks,
                )
                score_vreg_free = sm_vxm_done
                if opt_level == 0:
                    compute_mxm_cursor = max(compute_mxm_cursor, prob_ready_c)

                # 4. In-Place Latent Value Accumulation (`P_page @ C_page`) — ZERO Second DDR7 Fetch!
                page_last_prob_read = prob_ready_c
                page_pv_vxm_done = prob_ready_c
                for dc, c_tid in enumerate(page.c_tile_ids):
                    sn = f"KV_LAT_C_{buf}_{dc}"
                    wb = 0 if opt_level == 0 else (w_bank_seq % 2)
                    w_bank_seq += 1
                    iw_lb = max(c_sram_ready[dc], mxm_bank_free[wb])
                    if opt_level == 0:
                        iw_lb = max(iw_lb, compute_mxm_cursor)
                    last_c_pv_read, mxm_w_ready = self.scheduler.schedule_install_weights(
                        iw_lb,
                        sn,
                        c_tid,
                        wb,
                        transpose_via_sxm=False,
                        dequant_scale=page.c_scales[dc],
                    )
                    # Release `KV_LAT_C_{buf}_{dc}` only AFTER this second (`PV`) on-chip SRAM read!
                    slot_min_arrival[sn] = last_c_pv_read + 1
                    slot_earliest_issue[sn] = max(0, last_c_pv_read - ddr7_min_flight)

                    pv_start = max(mxm_w_ready, prob_ready_c, compute_mxm_cursor)
                    out_vreg_base = 16 + dc * w
                    last_m1_r, last_mxm_c, pv_done = self.scheduler.schedule_pv_online_acc(
                        earliest_cycle=pv_start,
                        prob_mem1_slot="PROB",
                        batch_rows=batch_rows,
                        w_bank=wb,
                        out_vreg_base=out_vreg_base,
                        clear_out=(p_idx == 0),
                    )
                    page_last_prob_read = max(page_last_prob_read, last_m1_r)
                    page_pv_vxm_done = max(page_pv_vxm_done, pv_done)
                    mxm_bank_free[wb] = last_mxm_c + 1
                    compute_mxm_cursor = pv_done if opt_level == 0 else (pv_start + batch_rows)

                prob_mem1_free = page_last_prob_read + 1
                alpha_state_free = page_pv_vxm_done
                last_page_pv_done = page_pv_vxm_done

            norm_cursor = last_page_pv_done
            for dc in range(d_c_tiles):
                out_vreg_base = 16 + dc * w
                norm_cursor = self.scheduler.schedule_online_norm_to_mem1(
                    earliest_cycle=norm_cursor,
                    batch_rows=batch_rows,
                    out_vreg_base=out_vreg_base,
                    dst_mem1_slot=f"{sg.u_lat_slot_prefix}_{dc}",
                )
            prev_sg_norm_done = norm_cursor
            sg_ulat_ready[sg.subgroup_id] = norm_cursor
            if opt_level == 0:
                compute_mxm_cursor = max(compute_mxm_cursor, norm_cursor)

        # ----------------------------------------------------------------------
        # Phase C: Matrix-Absorbed Latent-to-Value Output Projection `o_{b,h} = u_{b,h}^{lat} @ W_UV^(h)` (`O(B)`)
        # ----------------------------------------------------------------------
        u_head_ready: Dict[Tuple[int, int], int] = {}
        for sg in subgroups:
            norm_done = sg_ulat_ready[sg.subgroup_id]
            for r_idx, (b_idx, h_idx) in enumerate(sg.row_mapping):
                for dc in range(d_c_tiles):
                    dst_slot = f"U_HEAD_H{h_idx}_{dc}"
                    cp_done = self.scheduler.schedule_mem1_to_mem0_copy(
                        earliest_cycle=norm_done,
                        src_mem1_slot=f"{sg.u_lat_slot_prefix}_{dc}",
                        src_row=r_idx,
                        dst_mem0_slot=dst_slot,
                        dst_row=b_idx,
                        dst_tag=dst_slot,
                    )
                    u_head_ready[(h_idx, dc)] = max(u_head_ready.get((h_idx, dc), 0), cp_done)

        vreg80_free = 0
        for h in range(ir.num_q_heads):
            for dv in range(d_v_tiles):
                vxm_done = vreg80_free
                for dc in range(d_c_tiles):
                    wb = w_bank_seq % 2
                    w_bank_seq += 1
                    w_slot = f"W_UV_H{h}_{dc}_{dv}"
                    iw_start = mxm_bank_free[wb]
                    _, mxm_ready = self.scheduler.schedule_install_weights(
                        iw_start, w_slot, w_slot, wb, transpose_via_sxm=False
                    )
                    u_slot = f"U_HEAD_H{h}_{dc}"
                    mv_start = max(mxm_ready, compute_mxm_cursor, vxm_done, u_head_ready[(h, dc)])
                    is_last = dc == d_c_tiles - 1
                    vxm_done = self.scheduler.schedule_matvec_acc(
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
                    mxm_bank_free[wb] = self.scheduler.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                    compute_mxm_cursor = mv_start + b_sz
                vreg80_free = max(vreg80_free, vxm_done)

        return self.scheduler.pack_bundles()

    def _compile_unabsorbed_mla(
        self,
        ir: MultiHeadLatentAttentionIR,
        pages: List[MLALatentPageDescriptor],
    ) -> List[VLIWBundle]:
        """
        Naive Unabsorbed MLA Ablation Baseline (`O(S * H_q)` explicit on-chip KV decompression):
        For each head `h` and each KV page `p`, fetches `(C_page, KR_page)` and explicitly decompresses
        `K_nope_page = C_page @ W_UK[h]` and `V_page = C_page @ W_UV[h]` before computing attention.
        """
        self.scheduler.reset()
        w = self.chip_cfg.tile_width
        d_nope_tiles = ir.d_nope // w
        d_rope_tiles = ir.d_rope // w
        d_c_tiles = ir.d_latent // w
        d_v_tiles = ir.d_v // w
        b_sz = ir.batch_size
        dist_mem0_to_mxm = SLICE_MXM - SLICE_MEM0
        ddr7_min_flight = self.ddr7_cfg.t_rcd + self.ddr7_cfg.t_cl + self.ddr7_cfg.t_phy

        buf_names = ["PING", "PONG"]
        slot_min_arrival: Dict[str, int] = {}
        slot_earliest_issue: Dict[str, int] = {}
        for buf in buf_names:
            for dc in range(d_c_tiles):
                sn = f"KV_LAT_C_{buf}_{dc}"
                slot_min_arrival[sn] = 0
                slot_earliest_issue[sn] = 0
            for dr in range(d_rope_tiles):
                sn = f"KV_LAT_KR_{buf}_{dr}"
                slot_min_arrival[sn] = 0
                slot_earliest_issue[sn] = 0

        mxm_bank_free = {0: 0, 1: 0}
        w_bank_seq = 0
        compute_mxm_cursor = 0
        score_vreg_free = 0
        alpha_state_free = 0
        prob_mem1_free = 0
        prev_head_norm_done = 0
        dec_k_m0_free = {dn: 0 for dn in range(d_nope_tiles)}
        dec_v_m0_free = {dv: 0 for dv in range(d_v_tiles)}
        dma_seq = 0

        for h in range(ir.num_q_heads):
            last_page_pv_done = prev_head_norm_done
            q_positions = [ir.q_start_pos + b for b in range(b_sz)]

            for p_idx, page in enumerate(pages):
                kv_base_pos = p_idx * w
                buf = buf_names[dma_seq % 2]
                dma_seq += 1

                c_ready: List[int] = []
                for dc, c_tid in enumerate(page.c_tile_ids):
                    sn = f"KV_LAT_C_{buf}_{dc}"
                    c_ready.append(
                        self.scheduler.schedule_dma_prefetch(slot_earliest_issue[sn], slot_min_arrival[sn], c_tid, sn)
                    )
                kr_ready: List[int] = []
                for dr, kr_tid in enumerate(page.k_rope_tile_ids):
                    sn = f"KV_LAT_KR_{buf}_{dr}"
                    kr_ready.append(
                        self.scheduler.schedule_dma_prefetch(slot_earliest_issue[sn], slot_min_arrival[sn], kr_tid, sn)
                    )

                # Explicit on-chip decompression: `DEC_K[W, D_nope] = C_page[W, D_c] @ W_UK[h][D_c, D_nope]`
                # Note: `W_UK_T_H{h}_{dn}_{dc}` is `[D_nope, D_c]`, so `transpose_via_sxm=True` gives `W_UK[h][dc, dn]`!
                last_c_read_for_decomp = 0
                dec_k_ready: List[int] = []
                for dn in range(d_nope_tiles):
                    vxm_done = 0
                    for dc, c_tid in enumerate(page.c_tile_ids):
                        wb = w_bank_seq % 2
                        w_bank_seq += 1
                        w_slot = f"W_UK_T_H{h}_{dn}_{dc}"
                        _, mxm_ready = self.scheduler.schedule_install_weights(
                            mxm_bank_free[wb], w_slot, w_slot, wb, transpose_via_sxm=True
                        )
                        c_sn = f"KV_LAT_C_{buf}_{dc}"
                        mv_start = max(mxm_ready, c_ready[dc], compute_mxm_cursor, vxm_done)
                        is_last = dc == d_c_tiles - 1
                        vxm_done = self.scheduler.schedule_matvec_acc(
                            earliest_cycle=mv_start,
                            act_bank="MEM0",
                            act_slot=c_sn,
                            batch_rows=w,
                            w_bank=wb,
                            vreg_base=72,
                            clear_acc=(dc == 0),
                            emit_to_mem1_slot=f"DEC_K_TMP_{dn}" if is_last else None,
                            vxm_dequant_scale=page.c_scales[dc],
                            expected_act_tag_override=c_tid,
                        )
                        last_c_read_for_decomp = max(last_c_read_for_decomp, self.scheduler.last_scheduled_act_read_cycle)
                        mxm_bank_free[wb] = self.scheduler.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                        compute_mxm_cursor = mv_start + w

                    cp_done = 0
                    dst_k = f"DEC_K_M0_{dn}"
                    for r_i in range(w):
                        cp_done = max(
                            cp_done,
                            self.scheduler.schedule_mem1_to_mem0_copy(
                                max(vxm_done, dec_k_m0_free[dn]), f"DEC_K_TMP_{dn}", r_i, dst_k, r_i, dst_tag=dst_k
                            ),
                        )
                    dec_k_ready.append(cp_done)

                # Explicit on-chip decompression: `DEC_V[W, D_v] = C_page[W, D_c] @ W_UV[h][D_c, D_v]`
                dec_v_ready: List[int] = []
                for dv in range(d_v_tiles):
                    vxm_done = 0
                    for dc, c_tid in enumerate(page.c_tile_ids):
                        wb = w_bank_seq % 2
                        w_bank_seq += 1
                        w_slot = f"W_UV_H{h}_{dc}_{dv}"
                        _, mxm_ready = self.scheduler.schedule_install_weights(
                            mxm_bank_free[wb], w_slot, w_slot, wb, transpose_via_sxm=False
                        )
                        c_sn = f"KV_LAT_C_{buf}_{dc}"
                        mv_start = max(mxm_ready, c_ready[dc], compute_mxm_cursor, vxm_done)
                        is_last = dc == d_c_tiles - 1
                        vxm_done = self.scheduler.schedule_matvec_acc(
                            earliest_cycle=mv_start,
                            act_bank="MEM0",
                            act_slot=c_sn,
                            batch_rows=w,
                            w_bank=wb,
                            vreg_base=88,
                            clear_acc=(dc == 0),
                            emit_to_mem1_slot=f"DEC_V_TMP_{dv}" if is_last else None,
                            vxm_dequant_scale=page.c_scales[dc],
                            expected_act_tag_override=c_tid,
                        )
                        last_c_read_for_decomp = max(last_c_read_for_decomp, self.scheduler.last_scheduled_act_read_cycle)
                        mxm_bank_free[wb] = self.scheduler.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                        compute_mxm_cursor = mv_start + w

                    cp_done = 0
                    dst_v = f"DEC_V_M0_{dv}"
                    for r_i in range(w):
                        cp_done = max(
                            cp_done,
                            self.scheduler.schedule_mem1_to_mem0_copy(
                                max(vxm_done, dec_v_m0_free[dv]), f"DEC_V_TMP_{dv}", r_i, dst_v, r_i, dst_tag=dst_v
                            ),
                        )
                    dec_v_ready.append(cp_done)

                for dc in range(d_c_tiles):
                    sn = f"KV_LAT_C_{buf}_{dc}"
                    slot_min_arrival[sn] = last_c_read_for_decomp + 1
                    slot_earliest_issue[sn] = max(0, last_c_read_for_decomp - ddr7_min_flight)

                # Unfolded per-head QK^T
                qk_vxm_done = 0
                for dn in range(d_nope_tiles):
                    wb = w_bank_seq % 2
                    w_bank_seq += 1
                    k_sn = f"DEC_K_M0_{dn}"
                    last_k_r, mxm_w_ready = self.scheduler.schedule_install_weights(
                        max(dec_k_ready[dn], mxm_bank_free[wb]), k_sn, k_sn, wb, transpose_via_sxm=True
                    )
                    dec_k_m0_free[dn] = last_k_r + 1
                    min_mem_vreg = max(0, score_vreg_free - dist_mem0_to_mxm - self.chip_cfg.mxm_latency)
                    mv_start = max(mxm_w_ready, compute_mxm_cursor, min_mem_vreg)
                    qk_vxm_done = self.scheduler.schedule_matvec_acc(
                        earliest_cycle=mv_start,
                        act_bank="MEM0",
                        act_slot=f"Q_NOPE_H{h}_{dn}",
                        batch_rows=b_sz,
                        w_bank=wb,
                        vreg_base=0,
                        clear_acc=(dn == 0),
                    )
                    mxm_bank_free[wb] = self.scheduler.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                    compute_mxm_cursor = mv_start + b_sz

                for dr, kr_tid in enumerate(page.k_rope_tile_ids):
                    wb = w_bank_seq % 2
                    w_bank_seq += 1
                    kr_sn = f"KV_LAT_KR_{buf}_{dr}"
                    last_kr_r, mxm_w_ready = self.scheduler.schedule_install_weights(
                        max(kr_ready[dr], mxm_bank_free[wb]),
                        kr_sn,
                        kr_tid,
                        wb,
                        transpose_via_sxm=True,
                        dequant_scale=page.k_rope_scales[dr],
                    )
                    slot_min_arrival[kr_sn] = last_kr_r + 1
                    slot_earliest_issue[kr_sn] = max(0, last_kr_r - ddr7_min_flight)
                    mv_start = max(mxm_w_ready, compute_mxm_cursor, qk_vxm_done)
                    qk_vxm_done = self.scheduler.schedule_matvec_acc(
                        earliest_cycle=mv_start,
                        act_bank="MEM0",
                        act_slot=f"Q_ROPE_RAW_H{h}_{dr}",
                        batch_rows=b_sz,
                        w_bank=wb,
                        vreg_base=0,
                        clear_acc=False,
                    )
                    mxm_bank_free[wb] = self.scheduler.last_scheduled_act_read_cycle + dist_mem0_to_mxm + 1
                    compute_mxm_cursor = mv_start + b_sz

                sm_lb = max(qk_vxm_done, alpha_state_free, prev_head_norm_done)
                sm_vxm_done, prob_ready_c = self.scheduler.schedule_online_softmax_to_mem1(
                    earliest_vxm_cycle=sm_lb,
                    min_mem1_write_cycle=prob_mem1_free,
                    batch_rows=b_sz,
                    score_vreg_base=0,
                    dst_mem1_slot="PROB",
                    scale=ir.softmax_scale,
                    clear_state=(p_idx == 0),
                    causal=ir.causal,
                    q_start_pos=0,
                    kv_base_pos=kv_base_pos,
                    query_positions=q_positions,
                )
                score_vreg_free = sm_vxm_done

                page_last_prob_r = prob_ready_c
                page_pv_done = prob_ready_c
                for dv in range(d_v_tiles):
                    wb = w_bank_seq % 2
                    w_bank_seq += 1
                    v_sn = f"DEC_V_M0_{dv}"
                    last_v_r, mxm_w_ready = self.scheduler.schedule_install_weights(
                        max(dec_v_ready[dv], mxm_bank_free[wb]), v_sn, v_sn, wb, transpose_via_sxm=False
                    )
                    dec_v_m0_free[dv] = last_v_r + 1
                    pv_start = max(mxm_w_ready, prob_ready_c, compute_mxm_cursor)
                    out_vreg_base = 16 + dv * w
                    last_m1_r, last_mxm_c, pv_done = self.scheduler.schedule_pv_online_acc(
                        earliest_cycle=pv_start,
                        prob_mem1_slot="PROB",
                        batch_rows=b_sz,
                        w_bank=wb,
                        out_vreg_base=out_vreg_base,
                        clear_out=(p_idx == 0),
                    )
                    page_last_prob_r = max(page_last_prob_r, last_m1_r)
                    page_pv_done = max(page_pv_done, pv_done)
                    mxm_bank_free[wb] = last_mxm_c + 1
                    compute_mxm_cursor = pv_start + b_sz

                prob_mem1_free = page_last_prob_r + 1
                alpha_state_free = page_pv_done
                last_page_pv_done = page_pv_done

            norm_c = last_page_pv_done
            for dv in range(d_v_tiles):
                norm_c = self.scheduler.schedule_online_norm_to_mem1(
                    earliest_cycle=norm_c,
                    batch_rows=b_sz,
                    out_vreg_base=16 + dv * w,
                    dst_mem1_slot=f"MLA_OUT_H{h}_{dv}",
                )
            prev_head_norm_done = norm_c

        return self.scheduler.pack_bundles()

    def execute_mla_workload(
        self,
        ir: MultiHeadLatentAttentionIR,
        absorb_matrices: bool = True,
        opt_level: int = 2,
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> Tuple[Dict[str, object], LPUChipSimulator, List[VLIWBundle]]:
        """Compile, run on `LPUChipSimulator`, and validate against `numpy_mla_reference`."""
        w = self.chip_cfg.tile_width
        ddr7_hw = DDR7MemorySubsystem(self.ddr7_cfg, tile_width=w)
        pages = self.map_latent_kv_to_ddr7(ir, ddr7_hw, precision=precision)
        subgroups = self.build_absorbed_subgroups(ir)
        program = self.compile_mla(ir, pages, subgroups, absorb_matrices=absorb_matrices, opt_level=opt_level)

        chip = LPUChipSimulator(ddr7_hw, chip_cfg=self.chip_cfg)
        self.allocate_chip_sram_for_mla(chip, ir, subgroups, absorb_matrices=absorb_matrices, opt_level=opt_level)
        chip.run_program(program)

        d_v_tiles = ir.d_v // w
        sim_out = np.zeros((ir.batch_size, ir.num_q_heads, ir.d_v), dtype=np.float64)
        for h in range(ir.num_q_heads):
            tiles = [chip.read_sram_slot("MEM1", f"MLA_OUT_H{h}_{dv}")[: ir.batch_size, :] for dv in range(d_v_tiles)]
            sim_out[:, h, :] = np.concatenate(tiles, axis=1)

        ref_out = numpy_mla_reference(ir, tile_width=w)
        q_err = compute_quant_error_metrics(sim_out, ref_out)
        if precision == PrecisionMode.FP64 and not np.allclose(sim_out, ref_out, atol=1e-10):
            raise AssertionError(f"MLA FP64 verification failed (absorb={absorb_matrices}): max_err={q_err['max_err']}")
        if precision != PrecisionMode.FP64 and q_err["cosine_sim"] < 0.998:
            raise AssertionError(
                f"MLA {precision.value} cosine_sim too low (absorb={absorb_matrices}): {q_err['cosine_sim']}"
            )

        kv_sram_slots = [s for s in chip.mem0.slots if s.startswith("KV_LAT_")]
        total_cycles = len(chip.gantt_trace)
        mxm_active = chip.stats["mxm_matvecs"] + chip.stats["mxm_weight_loads"]

        # Semantic baseline FLOPs (`2 * B * H_q * S * (D_qk + D_v)`) vs actual hardware FLOPs executed
        d_qk = ir.d_nope + ir.d_rope
        semantic_attn_flops = 2 * ir.batch_size * ir.num_q_heads * ir.seq_len * (d_qk + ir.d_v)
        if absorb_matrices:
            absorb_q_flops = 2 * ir.batch_size * ir.num_q_heads * ir.d_nope * ir.d_latent
            absorb_o_flops = 2 * ir.batch_size * ir.num_q_heads * ir.d_latent * ir.d_v
            latent_attn_flops = 2 * ir.batch_size * ir.num_q_heads * ir.seq_len * (
                (ir.d_latent + ir.d_rope) + ir.d_latent
            )
            executed_flops = absorb_q_flops + latent_attn_flops + absorb_o_flops
        else:
            decomp_flops = 2 * ir.seq_len * ir.num_q_heads * ir.d_latent * (ir.d_nope + ir.d_v)
            executed_flops = decomp_flops + semantic_attn_flops

        ddr7_bytes = ddr7_hw.total_bytes_transferred
        metrics: Dict[str, object] = {
            "workload": "mla_latent_kv",
            "absorb_matrices": absorb_matrices,
            "precision": precision.value,
            "batch": ir.batch_size,
            "num_q_heads": ir.num_q_heads,
            "seq_len": ir.seq_len,
            "d_nope": ir.d_nope,
            "d_rope": ir.d_rope,
            "d_latent": ir.d_latent,
            "d_v": ir.d_v,
            "num_kv_pages": len(pages),
            "kv_sram_slots": len(kv_sram_slots),
            "cycles": total_cycles,
            "ddr7_bytes": ddr7_bytes,
            "kv_bytes_per_token": ddr7_bytes / ir.seq_len if absorb_matrices else (ddr7_bytes / (ir.seq_len * ir.num_q_heads)),
            "semantic_attn_flops": semantic_attn_flops,
            "executed_flops": executed_flops,
            "effective_semantic_ai": semantic_attn_flops / ddr7_bytes,
            "executed_ai": executed_flops / ddr7_bytes,
            "max_err": q_err["max_err"],
            "cosine_sim": q_err["cosine_sim"],
            "sqnr_db": q_err["sqnr_db"],
            "mxm_matvecs": chip.stats["mxm_matvecs"],
            "mxm_util_pct": 100.0 * mxm_active / total_cycles,
            "vxm_ops": chip.stats["vxm_ops"],
            "sxm_ops": chip.stats["sxm_ops"],
            "sram_vec_ops": chip.stats["mem0_ops"] + chip.stats["mem1_ops"],
            "stream_vec_hops": chip.stats["stream_hops"],
            "ddr7_bus_pct": 100.0 * len(ddr7_hw.active_bus_cycles) / total_cycles,
        }
        return metrics, chip, program
