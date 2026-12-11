"""Unit tests for Tier-2 off-chip DDR7 Bank-Group interleaving, tRC conflicts, and REFpb refresh blackout."""

import unittest
import numpy as np

from lpu_ddr7.config import DDR7Config
from lpu_ddr7.errors import DDR7TimingViolationError
from lpu_ddr7.hardware.ddr7 import DDR7MemorySubsystem, DDR7PhysicalAddr


class TestDDR7TimingModel(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = DDR7Config()
        self.ddr7 = DDR7MemorySubsystem(self.cfg, tile_width=8)

    def test_bank_group_interleaved_burst_achieves_tccd_s(self) -> None:
        addrs = [
            DDR7PhysicalAddr(channel=0, subchannel=0, bank_group=r % 4, bank=r // 4, row=0)
            for r in range(8)
        ]
        self.ddr7.load_tile_to_dram("T_FAST", np.ones((8, 8)), addrs)
        # Issue at cycle 60 (outside Bank 0 [0..17] and Bank 1 [29..46] REFpb windows)
        arrivals, _ = self.ddr7.compute_and_validate_burst(60, "T_FAST", check_hardware_state=True)
        diffs = [arrivals[i + 1] - arrivals[i] for i in range(7)]
        self.assertEqual(diffs, [self.cfg.t_ccd_s] * 7)

    def test_refpb_refresh_window_violation_detected(self) -> None:
        # Bank 0 refreshes during cycles [0 .. t_refpb-1]
        addrs = [
            DDR7PhysicalAddr(channel=0, subchannel=0, bank_group=r % 4, bank=0, row=0)
            for r in range(8)
        ]
        self.ddr7.load_tile_to_dram("T_REF_HIT", np.ones((8, 8)), addrs)
        with self.assertRaises(DDR7TimingViolationError):
            self.ddr7.compute_and_validate_burst(0, "T_REF_HIT", check_hardware_state=True)

    def test_same_bank_different_row_trc_conflict_detected(self) -> None:
        addrs0 = [
            DDR7PhysicalAddr(channel=1, subchannel=0, bank_group=r % 4, bank=(r // 4) + 1, row=0)
            for r in range(8)
        ]
        addrs1 = [
            DDR7PhysicalAddr(channel=1, subchannel=0, bank_group=r % 4, bank=(r // 4) + 1, row=1)
            for r in range(8)
        ]
        self.ddr7.load_tile_to_dram("T_ROW0", np.ones((8, 8)), addrs0)
        self.ddr7.load_tile_to_dram("T_ROW1", np.ones((8, 8)), addrs1)

        # Issue T_ROW0 at cycle 80 (safe from refresh), then immediately issue T_ROW1 within t_rc=38 cycles
        self.ddr7.compute_and_validate_burst(80, "T_ROW0", check_hardware_state=True)
        with self.assertRaises(DDR7TimingViolationError):
            self.ddr7.compute_and_validate_burst(90, "T_ROW1", check_hardware_state=True)


if __name__ == "__main__":
    unittest.main()
