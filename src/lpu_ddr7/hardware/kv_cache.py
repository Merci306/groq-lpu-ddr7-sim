"""Paged off-chip DDR7 KV-Cache manager supporting MHA/GQA, DeepSeek-style MLA Low-Rank Latent KV, and FP8/INT8."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from ..config import ChipConfig, DDR7Config
from ..quantization import PrecisionMode
from .ddr7 import DDR7MemorySubsystem, DDR7PhysicalAddr


@dataclass(frozen=True)
class KVPageDescriptor:
    """Metadata mapping one logical KV sequence page (W tokens) of a KV head to physical DDR7 tile IDs."""

    logical_page_idx: int
    physical_frame_id: int
    k_tile_ids: List[str]
    v_tile_ids: List[str]
    k_scales: List[float]
    v_scales: List[float]
    kv_head_idx: int = 0


@dataclass(frozen=True)
class MLALatentPageDescriptor:
    """
    Metadata mapping one logical MLA KV page (W tokens) to physical Tier-2 Off-Chip DDR7 tile IDs:
    - `c_tile_ids`     : Low-rank compressed joint KV latent tiles `C_KV[p*W:(p+1)*W, :]` (`d_latent // W` tiles),
                         shared across ALL `H_q` query heads AND dual-used for both Key content and Value latent!
    - `k_rope_tile_ids`: Decoupled shared RoPE key tiles `K_R[p*W:(p+1)*W, :]` (`d_rope // W` tiles),
                         shared across ALL `H_q` query heads!
    """

    logical_page_idx: int
    physical_frame_id: int
    c_tile_ids: List[str]
    k_rope_tile_ids: List[str]
    c_scales: List[float]
    k_rope_scales: List[float]


class DDR7PagedKVCache:
    """
    vLLM-style Paged KV-Cache stored in Tier-2 off-chip DDR7 (supporting MHA, GQA, MLA Low-Rank Latent KV,
    and FP64 / BF16 / FP8_E4M3 / INT8 precision modes).
    """

    def __init__(self, chip_cfg: Optional[ChipConfig] = None, ddr7_cfg: Optional[DDR7Config] = None):
        self.chip_cfg = chip_cfg or ChipConfig()
        self.ddr7_cfg = ddr7_cfg or DDR7Config()
        self.pages: Dict[int, KVPageDescriptor] = {}
        self.multi_head_pages: Dict[int, List[KVPageDescriptor]] = {}
        self.mla_pages: List[MLALatentPageDescriptor] = []

    def _frame_tile_row_addrs(self, physical_slot_seq: int) -> List[DDR7PhysicalAddr]:
        w = self.chip_cfg.tile_width
        cfg = self.ddr7_cfg
        ch = physical_slot_seq % cfg.num_channels
        subch = (physical_slot_seq // cfg.num_channels) % cfg.subchannels_per_ch
        bank = (physical_slot_seq // (cfg.num_channels * cfg.subchannels_per_ch)) % cfg.banks_per_bg
        dram_row = physical_slot_seq // (cfg.num_channels * cfg.subchannels_per_ch * cfg.banks_per_bg)

        addrs = []
        for r in range(w):
            bg = r % cfg.bank_groups
            b_eff = (bank + (r // cfg.bank_groups)) % cfg.banks_per_bg
            addrs.append(
                DDR7PhysicalAddr(
                    channel=ch,
                    subchannel=subch,
                    bank_group=bg,
                    bank=b_eff,
                    row=dram_row,
                )
            )
        return addrs

    def populate_kv_cache(
        self,
        k_full: np.ndarray,
        v_full: np.ndarray,
        target_ddr7: DDR7MemorySubsystem,
        shadow_ddr7: Optional[DDR7MemorySubsystem] = None,
        page_table: Optional[List[int]] = None,
        base_frame_offset: int = 64,
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> List[KVPageDescriptor]:
        per_head = self.populate_multi_head_kv_cache(
            k_full[:, None, :],
            v_full[:, None, :],
            target_ddr7=target_ddr7,
            shadow_ddr7=shadow_ddr7,
            page_table=page_table,
            base_frame_offset=base_frame_offset,
            precision=precision,
        )
        self.pages = {p.logical_page_idx: p for p in per_head[0]}
        return per_head[0]

    def populate_multi_head_kv_cache(
        self,
        k_full: np.ndarray,
        v_full: np.ndarray,
        target_ddr7: DDR7MemorySubsystem,
        shadow_ddr7: Optional[DDR7MemorySubsystem] = None,
        page_table: Optional[List[int]] = None,
        base_frame_offset: int = 64,
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> List[List[KVPageDescriptor]]:
        w = self.chip_cfg.tile_width
        if k_full.shape != v_full.shape or k_full.ndim != 3:
            raise ValueError(f"Expected matching 3D KV shapes [S, H_kv, D], got {k_full.shape} vs {v_full.shape}")
        seq_len, num_kv_heads, head_dim = k_full.shape
        if seq_len % w != 0 or head_dim % w != 0:
            raise ValueError(f"seq_len={seq_len} and head_dim={head_dim} must be divisible by tile_width={w}")

        num_pages = seq_len // w
        d_tiles = head_dim // w
        frames = list(range(num_pages)) if page_table is None else list(page_table)
        if len(frames) != num_pages or len(set(frames)) != num_pages:
            raise ValueError("page_table must provide one unique physical frame ID per logical KV page")

        self.multi_head_pages.clear()
        all_heads: List[List[KVPageDescriptor]] = []
        tiles_per_head_frame = 2 * d_tiles

        for kv_h in range(num_kv_heads):
            head_descs: List[KVPageDescriptor] = []
            for p_idx in range(num_pages):
                frame_id = frames[p_idx]
                k_ids: List[str] = []
                v_ids: List[str] = []
                k_scales: List[float] = []
                v_scales: List[float] = []
                k_page = k_full[p_idx * w : (p_idx + 1) * w, kv_h, :]
                v_page = v_full[p_idx * w : (p_idx + 1) * w, kv_h, :]

                frame_slot_base = (
                    base_frame_offset + (frame_id * num_kv_heads + kv_h) * tiles_per_head_frame
                )
                for d_idx in range(d_tiles):
                    k_sub = k_page[:, d_idx * w : (d_idx + 1) * w]
                    v_sub = v_page[:, d_idx * w : (d_idx + 1) * w]

                    k_phys_seq = frame_slot_base + d_idx
                    v_phys_seq = frame_slot_base + d_tiles + d_idx

                    k_tid = f"KV_H{kv_h}_F{frame_id}_P{p_idx}_K_D{d_idx}"
                    v_tid = f"KV_H{kv_h}_F{frame_id}_P{p_idx}_V_D{d_idx}"
                    k_addrs = self._frame_tile_row_addrs(k_phys_seq)
                    v_addrs = self._frame_tile_row_addrs(v_phys_seq)

                    ks = target_ddr7.load_tile_to_dram(k_tid, k_sub, k_addrs, precision=precision)
                    vs = target_ddr7.load_tile_to_dram(v_tid, v_sub, v_addrs, precision=precision)
                    if shadow_ddr7 is not None:
                        shadow_ddr7.load_tile_to_dram(k_tid, k_sub, k_addrs, precision=precision)
                        shadow_ddr7.load_tile_to_dram(v_tid, v_sub, v_addrs, precision=precision)

                    k_ids.append(k_tid)
                    v_ids.append(v_tid)
                    k_scales.append(ks)
                    v_scales.append(vs)

                head_descs.append(
                    KVPageDescriptor(
                        logical_page_idx=p_idx,
                        physical_frame_id=frame_id,
                        k_tile_ids=k_ids,
                        v_tile_ids=v_ids,
                        k_scales=k_scales,
                        v_scales=v_scales,
                        kv_head_idx=kv_h,
                    )
                )
            self.multi_head_pages[kv_h] = head_descs
            all_heads.append(head_descs)

        return all_heads

    def populate_mla_latent_kv_cache(
        self,
        c_kv_full: np.ndarray,
        k_rope_full: np.ndarray,
        target_ddr7: DDR7MemorySubsystem,
        shadow_ddr7: Optional[DDR7MemorySubsystem] = None,
        page_table: Optional[List[int]] = None,
        base_frame_offset: int = 64,
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> List[MLALatentPageDescriptor]:
        """
        Store compressed joint KV latent matrix `c_kv_full` `[S, D_c]` and decoupled shared RoPE key matrix
        `k_rope_full` `[S, D_r]` as non-contiguous DDR7 bank-group interleaved pages (`W` tokens per page).
        """
        w = self.chip_cfg.tile_width
        if c_kv_full.ndim != 2 or k_rope_full.ndim != 2 or c_kv_full.shape[0] != k_rope_full.shape[0]:
            raise ValueError(
                f"Expected 2D MLA caches [S, D_c] & [S, D_r], got {c_kv_full.shape} vs {k_rope_full.shape}"
            )
        seq_len, d_latent = c_kv_full.shape
        _, d_rope = k_rope_full.shape
        if seq_len % w != 0 or d_latent % w != 0 or d_rope % w != 0:
            raise ValueError(
                f"seq_len={seq_len}, d_latent={d_latent}, d_rope={d_rope} must be divisible by tile_width={w}"
            )

        num_pages = seq_len // w
        d_c_tiles = d_latent // w
        d_r_tiles = d_rope // w
        frames = list(range(num_pages)) if page_table is None else list(page_table)
        if len(frames) != num_pages or len(set(frames)) != num_pages:
            raise ValueError("page_table must provide one unique physical frame ID per logical MLA KV page")

        tiles_per_frame = d_c_tiles + d_r_tiles
        descs: List[MLALatentPageDescriptor] = []

        for p_idx in range(num_pages):
            frame_id = frames[p_idx]
            c_page = c_kv_full[p_idx * w : (p_idx + 1) * w, :]
            kr_page = k_rope_full[p_idx * w : (p_idx + 1) * w, :]
            frame_slot_base = base_frame_offset + frame_id * tiles_per_frame

            c_ids: List[str] = []
            kr_ids: List[str] = []
            c_scales: List[float] = []
            kr_scales: List[float] = []

            for dc in range(d_c_tiles):
                c_sub = c_page[:, dc * w : (dc + 1) * w]
                c_phys_seq = frame_slot_base + dc
                c_tid = f"MLA_F{frame_id}_P{p_idx}_CKV_D{dc}"
                c_addrs = self._frame_tile_row_addrs(c_phys_seq)
                cs = target_ddr7.load_tile_to_dram(c_tid, c_sub, c_addrs, precision=precision)
                if shadow_ddr7 is not None:
                    shadow_ddr7.load_tile_to_dram(c_tid, c_sub, c_addrs, precision=precision)
                c_ids.append(c_tid)
                c_scales.append(cs)

            for dr in range(d_r_tiles):
                kr_sub = kr_page[:, dr * w : (dr + 1) * w]
                kr_phys_seq = frame_slot_base + d_c_tiles + dr
                kr_tid = f"MLA_F{frame_id}_P{p_idx}_KROPE_D{dr}"
                kr_addrs = self._frame_tile_row_addrs(kr_phys_seq)
                krs = target_ddr7.load_tile_to_dram(kr_tid, kr_sub, kr_addrs, precision=precision)
                if shadow_ddr7 is not None:
                    shadow_ddr7.load_tile_to_dram(kr_tid, kr_sub, kr_addrs, precision=precision)
                kr_ids.append(kr_tid)
                kr_scales.append(krs)

            descs.append(
                MLALatentPageDescriptor(
                    logical_page_idx=p_idx,
                    physical_frame_id=frame_id,
                    c_tile_ids=c_ids,
                    k_rope_tile_ids=kr_ids,
                    c_scales=c_scales,
                    k_rope_scales=kr_scales,
                )
            )

        self.mla_pages = descs
        return descs
