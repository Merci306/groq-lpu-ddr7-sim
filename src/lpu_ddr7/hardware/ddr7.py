"""Tier-2 off-chip DDR7 / GDDR7 deterministic timing, 8-bit packed burst compression, and refresh state machine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from ..config import DDR7Config
from ..errors import DDR7TimingViolationError
from ..quantization import PrecisionMode, quantize_tile


@dataclass
class DDR7PhysicalAddr:
    channel: int
    subchannel: int
    bank_group: int
    bank: int
    row: int


@dataclass
class DDR7TileRecord:
    """
    A W×W matrix tile stored in off-chip DDR7.
    Under FP8_E4M3 or INT8 (`bytes_per_elem=1`), `data` holds raw unscaled quantized grid values
    and `rows_per_ddr7_burst=2` packs two 8-byte rows into each 16-byte DDR7 physical burst!
    """

    name: str
    data: np.ndarray
    row_addrs: List[DDR7PhysicalAddr]
    precision: PrecisionMode = PrecisionMode.FP64
    dequant_scale: float = 1.0


class DDR7MemorySubsystem:
    """Arbiter-free off-chip DDR7 memory array with BF16 vs FP8/INT8 burst-packing timing validator."""

    def __init__(self, cfg: DDR7Config, tile_width: int = 8):
        self.cfg = cfg
        self.tile_width = tile_width
        self.tiles: Dict[str, DDR7TileRecord] = {}
        self.bank_next_act_ready: Dict[Tuple[int, int, int, int], int] = {}
        self.bank_open_row: Dict[Tuple[int, int, int, int], Optional[int]] = {}
        self.subch_last_col_info: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.total_bytes_transferred: int = 0
        self.active_bus_cycles: Set[int] = set()

    def reset_timing_state(self) -> None:
        self.bank_next_act_ready.clear()
        self.bank_open_row.clear()
        self.subch_last_col_info.clear()
        self.total_bytes_transferred = 0
        self.active_bus_cycles.clear()

    def load_tile_to_dram(
        self,
        tile_id: str,
        matrix: np.ndarray,
        row_addrs: List[DDR7PhysicalAddr],
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> float:
        """Quantize (if BF16/FP8/INT8) and store tile in DDR7; returns per-tile `dequant_scale`."""
        if matrix.shape != (self.tile_width, self.tile_width):
            raise ValueError(f"Expected ({self.tile_width}, {self.tile_width}) tile, got {matrix.shape}")
        if len(row_addrs) != self.tile_width:
            raise ValueError(f"Expected {self.tile_width} row addresses, got {len(row_addrs)}")

        q_payload = quantize_tile(matrix, precision)
        self.tiles[tile_id] = DDR7TileRecord(
            name=tile_id,
            data=q_payload.q_grid,
            row_addrs=row_addrs,
            precision=precision,
            dequant_scale=q_payload.dequant_scale,
        )
        return q_payload.dequant_scale

    def get_tile_scale(self, tile_id: str) -> float:
        return self.tiles[tile_id].dequant_scale

    def compute_and_validate_burst(
        self, issue_cycle: int, tile_id: str, check_hardware_state: bool = True
    ) -> Tuple[List[int], np.ndarray]:
        """
        Compute exact per-row SRAM writeback arrival cycles for a tile read issued at `issue_cycle`.
        - For 16-bit modes (`BF16`/`FP64`, 2 B/elem): 1 row = 16 B -> 8 physical DDR7 bursts per 8×8 tile.
        - For 8-bit modes (`FP8_E4M3`/`INT8`, 1 B/elem): 2 rows = 16 B -> 4 packed DDR7 bursts per 8×8 tile
          (50% column commands, 50% bus cycles, 50% bytes transferred; DMA unpacker writes 2 rows per burst).
        """
        if tile_id not in self.tiles:
            raise DDR7TimingViolationError(f"Tile '{tile_id}' not found in off-chip DDR7")

        rec = self.tiles[tile_id]
        cfg = self.cfg
        rows_per_burst = rec.precision.rows_per_ddr7_burst
        bytes_per_elem = rec.precision.bytes_per_elem
        burst_indices = list(range(0, self.tile_width, rows_per_burst))

        arrival_cycles: List[int] = [0] * self.tile_width
        cmd_cursor = issue_cycle

        for b_idx, r_start in enumerate(burst_indices):
            addr = rec.row_addrs[b_idx]  # Use consecutive BG-striped addresses [0..num_bursts-1]
            bank_key = (addr.channel, addr.subchannel, addr.bank_group, addr.bank)
            subch_key = (addr.channel, addr.subchannel)

            # 1. Check per-bank periodic refresh blackout window (REFpb)
            for c_chk in range(cmd_cursor, cmd_cursor + cfg.t_rcd + 2):
                if cfg.is_bank_refreshing(c_chk, addr.bank) and check_hardware_state:
                    raise DDR7TimingViolationError(
                        f"[Cycle {c_chk}] DDR7 REFpb refresh collision: Tile={tile_id} burst={b_idx} "
                        f"hit refreshing Bank={addr.bank}"
                    )

            # 2. Check tCCD_S / tCCD_L column-to-column spacing within sub-channel
            if check_hardware_state and subch_key in self.subch_last_col_info:
                last_col_c, last_bg = self.subch_last_col_info[subch_key]
                min_gap = cfg.t_ccd_l if last_bg == addr.bank_group else cfg.t_ccd_s
                col_issue = cmd_cursor + cfg.t_rcd
                if col_issue - last_col_c < min_gap:
                    raise DDR7TimingViolationError(
                        f"[Cycle {col_issue}] DDR7 tCCD violation on SubCh={subch_key}: "
                        f"gap={col_issue - last_col_c}, required>={min_gap}"
                    )

            # 3. Check same-bank different-row activation interval (tRC)
            if check_hardware_state:
                ready_c = self.bank_next_act_ready.get(bank_key, 0)
                prev_row = self.bank_open_row.get(bank_key, None)
                if prev_row is not None and prev_row != addr.row and cmd_cursor < ready_c:
                    raise DDR7TimingViolationError(
                        f"[Cycle {cmd_cursor}] DDR7 tRC row conflict on Bank={bank_key}: "
                        f"ready at cycle {ready_c}, attempted row {addr.row}"
                    )
                self.bank_next_act_ready[bank_key] = cmd_cursor + cfg.t_rc
                self.bank_open_row[bank_key] = addr.row
                self.subch_last_col_info[subch_key] = (cmd_cursor + cfg.t_rcd, addr.bank_group)

            burst_visible_cycle = cmd_cursor + cfg.t_rcd + cfg.t_cl + cfg.t_phy + 1
            for r_off in range(rows_per_burst):
                arrival_cycles[r_start + r_off] = burst_visible_cycle

            if check_hardware_state:
                # Sustain data-bus occupancy across t_ccd_s cycles per physical burst
                for bus_off in range(cfg.t_ccd_s):
                    self.active_bus_cycles.add(cmd_cursor + cfg.t_rcd + cfg.t_cl + bus_off)
                self.total_bytes_transferred += rows_per_burst * self.tile_width * bytes_per_elem

            if b_idx + 1 < len(burst_indices):
                nxt = rec.row_addrs[b_idx + 1]
                same_subch = nxt.channel == addr.channel and nxt.subchannel == addr.subchannel
                if not same_subch:
                    cmd_cursor += 1
                elif nxt.bank_group != addr.bank_group:
                    cmd_cursor += cfg.t_ccd_s
                elif nxt.bank != addr.bank:
                    cmd_cursor += cfg.t_ccd_l
                else:
                    cmd_cursor += cfg.t_rc

        return arrival_cycles, rec.data
