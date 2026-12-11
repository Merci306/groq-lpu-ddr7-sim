"""Unit tests for Self-Attention with Paged Off-Chip DDR7 KV-Cache and VXM Online Softmax."""

import unittest
import numpy as np

from lpu_ddr7.config import ChipConfig, DDR7Config
from lpu_ddr7.hardware.ddr7 import DDR7MemorySubsystem
from lpu_ddr7.hardware.kv_cache import DDR7PagedKVCache
from lpu_ddr7.profiler.trace import run_attention_kv_workload


class TestAttentionAndPagedKVCache(unittest.TestCase):
    def test_non_contiguous_page_table_achieves_tccd_s_burst(self) -> None:
        chip_cfg = ChipConfig()
        ddr7_cfg = DDR7Config()
        ddr7 = DDR7MemorySubsystem(ddr7_cfg, tile_width=chip_cfg.tile_width)
        kv_mgr = DDR7PagedKVCache(chip_cfg, ddr7_cfg)

        rng = np.random.default_rng(123)
        k_mat = rng.normal(size=(32, 16))
        v_mat = rng.normal(size=(32, 16))
        # Non-contiguous physical frame table (4 logical pages mapped to scattered frames)
        pages = kv_mgr.populate_kv_cache(k_mat, v_mat, target_ddr7=ddr7, page_table=[11, 3, 27, 8])
        self.assertEqual([p.physical_frame_id for p in pages], [11, 3, 27, 8])

        # Verify a tile burst achieves 1-cycle (tCCD_S) spacing between consecutive rows
        arrivals, _ = ddr7.compute_and_validate_burst(60, pages[1].k_tile_ids[0], check_hardware_state=True)
        diffs = [arrivals[i + 1] - arrivals[i] for i in range(7)]
        self.assertEqual(diffs, [ddr7_cfg.t_ccd_s] * 7)

    def test_decode_batch1_attention_o0_and_o2_match_fp64_reference(self) -> None:
        m_o0, _, _ = run_attention_kv_workload(batch_size=1, seq_len=64, head_dim=16, opt_level=0, causal=False)
        m_o2, _, _ = run_attention_kv_workload(batch_size=1, seq_len=64, head_dim=16, opt_level=2, causal=False)

        self.assertLess(float(m_o0["max_err"]), 1e-12)
        self.assertLess(float(m_o2["max_err"]), 1e-12)
        speedup = int(m_o0["cycles"]) / int(m_o2["cycles"])
        self.assertGreater(speedup, 2.5)

    def test_causal_chunk_attention_handles_partial_and_full_masked_pages(self) -> None:
        # q_start_pos=44 with batch=8 -> query positions 44..51 against KV tokens 0..63:
        # Page 5 (40..47) is partially masked, Page 6 (48..55) is partially masked,
        # and Page 7 (56..63) is 100% masked (-inf) for all 8 queries!
        m_o2, _, _ = run_attention_kv_workload(
            batch_size=8,
            seq_len=64,
            head_dim=16,
            opt_level=2,
            causal=True,
            q_start_pos=44,
        )
        self.assertLess(float(m_o2["max_err"]), 1e-12)

    def test_constant_o1_onchip_kv_sram_footprint_across_context_lengths(self) -> None:
        m_32, _, _ = run_attention_kv_workload(batch_size=1, seq_len=32, head_dim=16, opt_level=2)
        m_128, _, _ = run_attention_kv_workload(batch_size=1, seq_len=128, head_dim=16, opt_level=2)

        # Even as KV pages grow 4x (4 pages -> 16 pages), on-chip MEM0 uses strictly 2 Ping-Pong KV slots!
        self.assertEqual(int(m_32["kv_sram_slots"]), 2)
        self.assertEqual(int(m_128["kv_sram_slots"]), 2)
        self.assertLess(float(m_128["max_err"]), 1e-12)


if __name__ == "__main__":
    unittest.main()
