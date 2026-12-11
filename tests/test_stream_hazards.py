"""Unit tests for arbiter-free 1D stream register hazards and SRAM RAW/WAR tag checking."""

import unittest
import numpy as np

from lpu_ddr7.config import DDR7Config
from lpu_ddr7.errors import (
    EmptyStreamReadError,
    SRAMTagHazardError,
    StreamCollisionError,
    StreamOverflowError,
)
from lpu_ddr7.hardware.chip import LPUChipSimulator
from lpu_ddr7.hardware.ddr7 import DDR7MemorySubsystem
from lpu_ddr7.isa.bundle import VLIWBundle
from lpu_ddr7.isa.instructions import MEMOp, MXMOp, StreamDir, SXMOp


class TestStreamAndSRAMHazards(unittest.TestCase):
    def setUp(self) -> None:
        self.ddr7 = DDR7MemorySubsystem(DDR7Config())
        self.chip = LPUChipSimulator(self.ddr7)
        self.chip.allocate_sram_slot("MEM0", "ACT", init_data=np.ones((8, 8)), tag="ACT_V1")

    def test_one_cycle_premature_stream_read_raises(self) -> None:
        # MEM0 (Slice 1) -> MXM (Slice 3) requires 2 hops; reading at cycle 1 must fail
        prog = [
            VLIWBundle(mem0=MEMOp("READ", "ACT", 0, StreamDir.EAST, 0, expected_tag="ACT_V1")),
            VLIWBundle(mxm=MXMOp("INSTALL_WEIGHT", 0, StreamDir.EAST, 0, row=0)),
        ]
        with self.assertRaises(EmptyStreamReadError):
            self.chip.run_program(prog)

    def test_exact_two_hop_arrival_succeeds(self) -> None:
        prog = [
            VLIWBundle(mem0=MEMOp("READ", "ACT", 0, StreamDir.EAST, 0, expected_tag="ACT_V1")),
            VLIWBundle(),
            VLIWBundle(mxm=MXMOp("INSTALL_WEIGHT", 0, StreamDir.EAST, 0, row=0)),
        ]
        self.chip.run_program(prog)
        np.testing.assert_allclose(self.chip.mxm.weight_banks[0][0], np.ones(8))

    def test_stream_rear_end_collision_raises(self) -> None:
        # Cycle 0: MEM0 injects onto E0 @ Slice 1 -> shifts to Slice 2 at Cycle 1
        # Cycle 1: SXM (Slice 2) tries to inject a new transpose column onto E0 @ Slice 2 without consuming E0!
        prog = [
            VLIWBundle(mem0=MEMOp("READ", "ACT", 0, StreamDir.EAST, 0, expected_tag="ACT_V1")),
            VLIWBundle(sxm=SXMOp("TRANSPOSE_EMIT", out_dir=StreamDir.EAST, out_stream=0, index=0)),
        ]
        with self.assertRaises(StreamCollisionError):
            self.chip.run_program(prog)

    def test_unconsumed_stream_overflow_raises(self) -> None:
        # Vector injected onto EAST[0] with no consumer eventually falls off Slice 5
        prog = [VLIWBundle(mem0=MEMOp("READ", "ACT", 0, StreamDir.EAST, 0, expected_tag="ACT_V1"))] + [
            VLIWBundle() for _ in range(6)
        ]
        with self.assertRaises(StreamOverflowError):
            self.chip.run_program(prog)

    def test_sram_stale_or_wrong_tag_raises(self) -> None:
        prog = [
            VLIWBundle(mem0=MEMOp("READ", "ACT", 0, StreamDir.EAST, 0, expected_tag="WRONG_TILE_TAG")),
        ]
        with self.assertRaises(SRAMTagHazardError):
            self.chip.run_program(prog)


if __name__ == "__main__":
    unittest.main()
