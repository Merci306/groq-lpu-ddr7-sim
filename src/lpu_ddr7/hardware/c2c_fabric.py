"""Arbiter-free, zero-FIFO deterministic Chip-to-Chip (C2C) SerDes Ring, 2D Mesh, & All-to-All fabric."""

from __future__ import annotations

from typing import Dict, Optional, Set, Tuple
import numpy as np

from ..config import C2CConfig, ChipConfig
from ..errors import C2CLinkHazardError


class DeterministicC2CRing:
    """
    Groq-style plesiochronous lockstep Chip-to-Chip SerDes fabric.
    - Supports homogeneous rings, 2D hierarchical pods (`intra_group_size` fast intra-board links +
      `inter_hop_latency` cross-rack optical links), bidirectional 1F1B, and MoE All-to-All P2P dispatch/combine.
    - Strictly ZERO RX FIFOs and ZERO hardware flow-control backpressure:
      * Premature/empty RECV or unconsumed arriving packet immediately raises `C2CLinkHazardError`.
    """

    def __init__(
        self,
        num_chips: int,
        c2c_cfg: Optional[C2CConfig] = None,
        chip_cfg: Optional[ChipConfig] = None,
    ):
        if num_chips < 1:
            raise ValueError(f"num_chips must be >= 1, got {num_chips}")
        self.num_chips = num_chips
        self.cfg = c2c_cfg or C2CConfig()
        self.chip_cfg = chip_cfg or ChipConfig()

        self._in_flight: Dict[Tuple[int, int], np.ndarray] = {}
        self._tx_issued_this_cycle: Set[Tuple[int, int]] = set()
        self._rx_consumed_this_cycle: Set[Tuple[int, int]] = set()
        self._link_free_at: Dict[Tuple[int, int], int] = {}  # directed link -> first cycle it can accept a new flit

        self.total_packets_sent: int = 0
        self.total_bytes_transferred: int = 0
        self.intra_group_bytes: int = 0
        self.inter_group_bytes: int = 0
        self.active_link_cycles: Set[int] = set()
        self.directional_bytes: Dict[Tuple[int, int], int] = {}

    def reset(self) -> None:
        self._in_flight.clear()
        self._tx_issued_this_cycle.clear()
        self._rx_consumed_this_cycle.clear()
        self._link_free_at.clear()
        self.total_packets_sent = 0
        self.total_bytes_transferred = 0
        self.intra_group_bytes = 0
        self.inter_group_bytes = 0
        self.active_link_cycles.clear()
        self.directional_bytes.clear()

    def transmit(
        self,
        cycle: int,
        src_rank: int,
        vec: np.ndarray,
        dst_rank: Optional[int] = None,
    ) -> int:
        if self.num_chips < 2:
            raise C2CLinkHazardError("Cannot transmit C2C packet on single-chip topology")
        if (cycle, src_rank) in self._tx_issued_this_cycle:
            raise C2CLinkHazardError(f"[Cycle {cycle}] Rank {src_rank} C2C TX port collision")

        target_rank = ((src_rank + 1) % self.num_chips) if dst_rank is None else dst_rank
        if not (0 <= target_rank < self.num_chips) or target_rank == src_rank:
            raise C2CLinkHazardError(f"[Cycle {cycle}] Invalid C2C route {src_rank} -> {target_rank}")

        flit_cycles = max(1, getattr(self.cfg, "flit_cycles", 1))
        link = (src_rank, target_rank)
        if cycle < self._link_free_at.get(link, 0):
            raise C2CLinkHazardError(
                f"[Cycle {cycle}] Link {src_rank}->{target_rank} still serializing previous flit "
                f"(free at {self._link_free_at[link]}, flit_cycles={flit_cycles})"
            )
        self._link_free_at[link] = cycle + flit_cycles
        arrival_cycle = cycle + self.cfg.eff_latency(src_rank, target_rank)
        key = (arrival_cycle, target_rank)
        if key in self._in_flight:
            raise C2CLinkHazardError(
                f"[Cycle {cycle}] C2C arrival slot collision for dst_rank={target_rank} at cycle {arrival_cycle}"
            )

        flit_bytes = self.chip_cfg.tile_width * self.cfg.elem_bytes
        self._tx_issued_this_cycle.add((cycle, src_rank))
        self._in_flight[key] = vec.copy()
        self.total_packets_sent += 1
        self.total_bytes_transferred += flit_bytes
        if self.cfg.is_inter_group_link(src_rank, target_rank):
            self.inter_group_bytes += flit_bytes
        else:
            self.intra_group_bytes += flit_bytes
        self.active_link_cycles.add(cycle)
        pair = (src_rank, target_rank)
        self.directional_bytes[pair] = self.directional_bytes.get(pair, 0) + flit_bytes
        return arrival_cycle

    def receive(self, cycle: int, dst_rank: int) -> np.ndarray:
        key = (cycle, dst_rank)
        if key not in self._in_flight:
            raise C2CLinkHazardError(
                f"[Cycle {cycle}] Rank {dst_rank} C2C empty RX hazard: expected arriving packet, but link is empty!"
            )
        self._rx_consumed_this_cycle.add(key)
        return self._in_flight.pop(key)

    def end_of_cycle_check(self, cycle: int) -> None:
        """Verify zero arriving packets were left unconsumed at `cycle` (strict zero-FIFO contract)."""
        for (arr_c, dst_rank) in list(self._in_flight.keys()):
            if arr_c == cycle:
                raise C2CLinkHazardError(
                    f"[Cycle {cycle}] Rank {dst_rank} dropped unconsumed arriving C2C packet (no hardware RX FIFO)!"
                )

    def assert_drained(self) -> None:
        if self._in_flight:
            earliest = min(self._in_flight.keys())
            raise C2CLinkHazardError(
                f"Cluster program terminated with undrained in-flight C2C packets (next at cycle {earliest[0]} -> Rank {earliest[1]})"
            )
