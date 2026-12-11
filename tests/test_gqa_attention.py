"""Unit tests for Grouped-Query Attention (GQA) vs Multi-Head Attention (MHA) over Paged DDR7 KV-Cache."""

import unittest

from lpu_ddr7.profiler.trace import run_gqa_kv_workload


class TestGroupedQueryAttention(unittest.TestCase):
    def test_mha_gqa2_gqa4_gqa8_arithmetic_intensity_and_speedup_scaling(self) -> None:
        m_mha, _, _ = run_gqa_kv_workload(batch_size=1, num_q_heads=8, num_kv_heads=8, seq_len=64, head_dim=16)
        m_gqa2, _, _ = run_gqa_kv_workload(batch_size=1, num_q_heads=8, num_kv_heads=4, seq_len=64, head_dim=16)
        m_gqa4, _, _ = run_gqa_kv_workload(batch_size=1, num_q_heads=8, num_kv_heads=2, seq_len=64, head_dim=16)
        m_gqa8, _, _ = run_gqa_kv_workload(batch_size=1, num_q_heads=8, num_kv_heads=1, seq_len=64, head_dim=16)

        for m in (m_mha, m_gqa2, m_gqa4, m_gqa8):
            self.assertLess(float(m["max_err"]), 1e-12)
            self.assertEqual(int(m["kv_sram_slots"]), 2)

        # Verify linear Roofline Arithmetic Intensity scaling: 1.0 -> 2.0 -> 4.0 -> 8.0 FLOPs/Byte
        self.assertAlmostEqual(float(m_mha["arithmetic_intensity"]), 1.0, places=6)
        self.assertAlmostEqual(float(m_gqa2["arithmetic_intensity"]), 2.0, places=6)
        self.assertAlmostEqual(float(m_gqa4["arithmetic_intensity"]), 4.0, places=6)
        self.assertAlmostEqual(float(m_gqa8["arithmetic_intensity"]), 8.0, places=6)

        # Verify strictly monotonic cycle reduction: MHA > GQA-2 > GQA-4 > GQA-8
        self.assertGreater(int(m_mha["cycles"]), int(m_gqa2["cycles"]))
        self.assertGreater(int(m_gqa2["cycles"]), int(m_gqa4["cycles"]))
        self.assertGreater(int(m_gqa4["cycles"]), int(m_gqa8["cycles"]))

    def test_query_group_folding_compiler_pass_beats_unfolded_gqa(self) -> None:
        m_unfolded, _, _ = run_gqa_kv_workload(
            batch_size=1, num_q_heads=8, num_kv_heads=1, seq_len=64, head_dim=16, fold_query_groups=False
        )
        m_folded, _, _ = run_gqa_kv_workload(
            batch_size=1, num_q_heads=8, num_kv_heads=1, seq_len=64, head_dim=16, fold_query_groups=True
        )
        self.assertLess(float(m_unfolded["max_err"]), 1e-12)
        self.assertLess(float(m_folded["max_err"]), 1e-12)
        # Spatial Query-Group Folding reduces DDR7 KV bytes 8x and achieves >5x speedup
        self.assertEqual(int(m_unfolded["ddr7_bytes"]), 8 * int(m_folded["ddr7_bytes"]))
        self.assertGreater(int(m_unfolded["cycles"]) / int(m_folded["cycles"]), 5.0)

    def test_multi_token_causal_gqa_preserves_per_token_masking(self) -> None:
        # Batch=2 tokens (positions 46, 47), 8 Q heads, 2 KV heads (G=4 -> 2*4=8 folded rows per KV head)
        m, _, _ = run_gqa_kv_workload(
            batch_size=2,
            num_q_heads=8,
            num_kv_heads=2,
            seq_len=64,
            head_dim=16,
            causal=True,
            q_start_pos=46,
        )
        self.assertLess(float(m["max_err"]), 1e-12)

    def test_oversized_batch_times_group_subchunking(self) -> None:
        # Batch=4 * G=4 = 16 rows (> tile_width=8) -> compiler automatically chunks into two 8-row passes
        m, _, _ = run_gqa_kv_workload(
            batch_size=4,
            num_q_heads=8,
            num_kv_heads=2,
            seq_len=32,
            head_dim=16,
            causal=True,
        )
        self.assertLess(float(m["max_err"]), 1e-12)


if __name__ == "__main__":
    unittest.main()
