"""1D bidirectional East/West Stream Register conveyor-belt interconnect."""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np

from ..config import SLICE_NAMES
from ..errors import EmptyStreamReadError, StreamCollisionError, StreamOverflowError
from ..isa.instructions import StreamDir


class StreamFabric:
    """
    Groq-style arbiter-free 1D stream register array.
    Every rising clock edge shifts EAST lanes by +1 slice and WEST lanes by -1 slice.
    """

    def __init__(self, num_slices: int = 6, num_streams: int = 8):
        self.num_slices = num_slices
        self.num_streams = num_streams
        self.lanes: Dict[StreamDir, List[List[Optional[np.ndarray]]]] = {
            StreamDir.EAST: [[None] * num_slices for _ in range(num_streams)],
            StreamDir.WEST: [[None] * num_slices for _ in range(num_streams)],
        }
        self._post_exec: Optional[Dict[StreamDir, List[List[Optional[np.ndarray]]]]] = None
        self.total_hops: int = 0

    def reset(self) -> None:
        for d in (StreamDir.EAST, StreamDir.WEST):
            for sid in range(self.num_streams):
                for sl in range(self.num_slices):
                    self.lanes[d][sid][sl] = None
        self._post_exec = None
        self.total_hops = 0

    def consume(self, cycle: int, direction: StreamDir, stream_id: int, slice_idx: int) -> np.ndarray:
        val = self.lanes[direction][stream_id][slice_idx]
        if val is None:
            raise EmptyStreamReadError(
                f"[Cycle {cycle}] Empty stream read at {SLICE_NAMES[slice_idx]}: "
                f"{direction.name}[{stream_id}] @ Slice {slice_idx} has no arriving vector"
            )
        self.lanes[direction][stream_id][slice_idx] = None
        return val

    def begin_injection_phase(self) -> None:
        self._post_exec = {
            StreamDir.EAST: [row[:] for row in self.lanes[StreamDir.EAST]],
            StreamDir.WEST: [row[:] for row in self.lanes[StreamDir.WEST]],
        }

    def inject(
        self, cycle: int, direction: StreamDir, stream_id: int, slice_idx: int, vec: np.ndarray
    ) -> None:
        assert self._post_exec is not None
        if self._post_exec[direction][stream_id][slice_idx] is not None:
            raise StreamCollisionError(
                f"[Cycle {cycle}] Stream collision at {SLICE_NAMES[slice_idx]}: "
                f"{direction.name}[{stream_id}] @ Slice {slice_idx} already occupied"
            )
        self._post_exec[direction][stream_id][slice_idx] = vec.copy()

    def advance_clock_edge(self, cycle: int) -> None:
        assert self._post_exec is not None
        nxt: Dict[StreamDir, List[List[Optional[np.ndarray]]]] = {
            StreamDir.EAST: [[None] * self.num_slices for _ in range(self.num_streams)],
            StreamDir.WEST: [[None] * self.num_slices for _ in range(self.num_streams)],
        }
        for sid in range(self.num_streams):
            for sl in range(self.num_slices):
                e_val = self._post_exec[StreamDir.EAST][sid][sl]
                if e_val is not None:
                    if sl + 1 >= self.num_slices:
                        raise StreamOverflowError(
                            f"[Cycle {cycle}] Unconsumed vector overflowed EAST[{sid}] at boundary Slice {sl}"
                        )
                    nxt[StreamDir.EAST][sid][sl + 1] = e_val
                    self.total_hops += 1

                w_val = self._post_exec[StreamDir.WEST][sid][sl]
                if w_val is not None:
                    if sl - 1 < 0:
                        raise StreamOverflowError(
                            f"[Cycle {cycle}] Unconsumed vector overflowed WEST[{sid}] at boundary Slice {sl}"
                        )
                    nxt[StreamDir.WEST][sid][sl - 1] = w_val
                    self.total_hops += 1

        self.lanes = nxt
        self._post_exec = None

    def assert_drained(self) -> None:
        for d in (StreamDir.EAST, StreamDir.WEST):
            for sid in range(self.num_streams):
                for sl in range(self.num_slices):
                    if self.lanes[d][sid][sl] is not None:
                        raise StreamOverflowError(
                            f"Program terminated with undrained payload in {d.name}[{sid}] @ Slice {sl}"
                        )
