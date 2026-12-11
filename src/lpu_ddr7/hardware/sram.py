"""Tier-1 on-chip direct-addressed SRAM scratchpad with RAW/WAR data tag verification."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np

from ..errors import SRAMTagHazardError


class OnChipSRAMBank:
    """Direct-addressed multi-slot SRAM bank (MEM0 or MEM1) with cycle readiness & version tags."""

    def __init__(self, name: str, tile_width: int = 8):
        self.name = name
        self.tile_width = tile_width
        self.slots: Dict[str, np.ndarray] = {}
        self.ready_cycle: Dict[Tuple[str, int], int] = {}
        self.cell_tag: Dict[Tuple[str, int], Optional[str]] = {}

    def allocate_slot(
        self, slot_name: str, init_data: Optional[np.ndarray] = None, tag: Optional[str] = None
    ) -> None:
        if init_data is None:
            arr = np.zeros((self.tile_width, self.tile_width), dtype=np.float64)
        else:
            arr = init_data.astype(np.float64).copy()
        self.slots[slot_name] = arr
        for r in range(self.tile_width):
            self.ready_cycle[(slot_name, r)] = 0 if init_data is not None else 10**9
            self.cell_tag[(slot_name, r)] = tag if init_data is not None else None

    def has_slot(self, slot_name: str) -> bool:
        return slot_name in self.slots

    def read_slot_matrix(self, slot_name: str) -> np.ndarray:
        return self.slots[slot_name].copy()

    def dma_write_row(self, cycle: int, slot_name: str, row: int, vec: np.ndarray, tag: str) -> None:
        self.slots[slot_name][row, :] = vec.copy()
        self.ready_cycle[(slot_name, row)] = cycle
        self.cell_tag[(slot_name, row)] = tag

    def stream_write_row(
        self, cycle: int, slot_name: str, row: int, vec: np.ndarray, tag: Optional[str] = None
    ) -> None:
        self.slots[slot_name][row, :] = vec.copy()
        self.ready_cycle[(slot_name, row)] = cycle + 1
        self.cell_tag[(slot_name, row)] = tag

    def stream_read_row(
        self, cycle: int, slot_name: str, row: int, expected_tag: Optional[str] = None
    ) -> np.ndarray:
        ready_at = self.ready_cycle.get((slot_name, row), 10**9)
        if cycle < ready_at:
            raise SRAMTagHazardError(
                f"[Cycle {cycle}] {self.name} RAW hazard: {slot_name}[{row}] read before data ready (ready at {ready_at})"
            )
        actual_tag = self.cell_tag.get((slot_name, row))
        if expected_tag is not None and actual_tag != expected_tag:
            raise SRAMTagHazardError(
                f"[Cycle {cycle}] {self.name} tag mismatch (RAW/WAR): expected '{expected_tag}' "
                f"in {slot_name}[{row}], found '{actual_tag}'"
            )
        return self.slots[slot_name][row, :].copy()
