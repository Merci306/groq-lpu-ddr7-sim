"""Compiler Pass 1: Off-chip DDR7 Bank-Group interleaving, quantization packing, and address placement."""

from __future__ import annotations

from typing import Dict, List

from ..config import ChipConfig, DDR7Config
from ..hardware.ddr7 import DDR7MemorySubsystem, DDR7PhysicalAddr
from ..quantization import PrecisionMode
from .ir import SwiGLUGraphIR


class DDR7LayoutPass:
    """
    Partitions large weight tensors into W×W tiles, optionally quantizes them to BF16 / FP8_E4M3 / INT8,
    and stripes consecutive bursts across distinct Bank Groups (BG 0 -> 1 -> 2 -> 3).
    Supports optional `prefix` and `base_tile_seq` so multi-layer stages map cleanly onto one DDR7 node.
    """

    def __init__(self, chip_cfg: ChipConfig, ddr7_cfg: DDR7Config):
        self.chip_cfg = chip_cfg
        self.ddr7_cfg = ddr7_cfg

    def apply(
        self,
        ir: SwiGLUGraphIR,
        target_ddr7: DDR7MemorySubsystem,
        shadow_ddr7: DDR7MemorySubsystem,
        precision: PrecisionMode = PrecisionMode.FP64,
        prefix: str = "",
        base_tile_seq: int = 0,
    ) -> Dict[str, List[List[str]]]:
        w = self.chip_cfg.tile_width
        cfg = self.ddr7_cfg
        tile_map: Dict[str, List[List[str]]] = {}
        global_tile_seq = base_tile_seq

        for name, mat in (("W_gate", ir.w_gate), ("W_up", ir.w_up), ("W_down_t", ir.w_down_t)):
            rows, cols = mat.shape
            if rows % w != 0 or cols % w != 0:
                raise ValueError(f"Weight {name} shape {mat.shape} must be divisible by tile_width={w}")
            rt, ct = rows // w, cols // w
            grid: List[List[str]] = []

            for i in range(rt):
                row_ids: List[str] = []
                for j in range(ct):
                    tid = f"{prefix}{name}_T{i}_{j}"
                    sub_mat = mat[i * w : (i + 1) * w, j * w : (j + 1) * w]

                    ch = global_tile_seq % cfg.num_channels
                    subch = (global_tile_seq // cfg.num_channels) % cfg.subchannels_per_ch
                    bank = (global_tile_seq // (cfg.num_channels * cfg.subchannels_per_ch)) % cfg.banks_per_bg
                    dram_row = global_tile_seq // (
                        cfg.num_channels * cfg.subchannels_per_ch * cfg.banks_per_bg
                    )

                    row_addrs = []
                    for r in range(w):
                        bg = r % cfg.bank_groups
                        b_eff = (bank + (r // cfg.bank_groups)) % cfg.banks_per_bg
                        row_addrs.append(
                            DDR7PhysicalAddr(
                                channel=ch,
                                subchannel=subch,
                                bank_group=bg,
                                bank=b_eff,
                                row=dram_row,
                            )
                        )

                    target_ddr7.load_tile_to_dram(tid, sub_mat, row_addrs, precision=precision)
                    shadow_ddr7.load_tile_to_dram(tid, sub_mat, row_addrs, precision=precision)
                    row_ids.append(tid)
                    global_tile_seq += 1
                grid.append(row_ids)
            tile_map[name] = grid

        return tile_map
