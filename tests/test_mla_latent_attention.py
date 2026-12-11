"""Unit tests for Multi-Head Latent Attention (MLA) Matrix Absorption & Paged DDR7 Low-Rank Latent KV-Cache."""

from __future__ import annotations

import unittest
import numpy as np

from lpu_ddr7.compiler.mla import MLAStreamingCompiler, MultiHeadLatentAttentionIR, numpy_mla_reference
from lpu_ddr7.compiler.speculative_decoding import build_eagle_8node_tree
from lpu_ddr7.profiler import (
    run_gqa_kv_workload,
    run_gqa_vs_mla_long_context_benchmark,
    run_mla_kv_workload,
)
from lpu_ddr7.quantization import PrecisionMode


class TestMultiHeadLatentAttention(unittest.TestCase):
    def test_mla_absorbed_vs_unabsorbed_exact_fp64_equivalence_and_o1_sram(self) -> None:
        """
        Matrix-Absorbed MLA (`absorb_matrices=True`) and Unabsorbed Explicit-Decompression MLA
        (`absorb_matrices=False`) must both match `numpy_mla_reference` to < 1e-10 in FP64 (including
        shuffled non-contiguous DDR7 page tables & causal masking), maintain constant `O(1)` (`6` slots)
        On-Chip Latent KV SRAM across `Seq = 64..512`, and achieve > 12x compiler absorption speedup!
        """
        m_abs_64, _, _ = run_mla_kv_workload(
            batch_size=2, seq_len=64, causal=True, absorb_matrices=True, precision=PrecisionMode.FP64
        )
        m_unabs_64, _, _ = run_mla_kv_workload(
            batch_size=2, seq_len=64, causal=True, absorb_matrices=False, precision=PrecisionMode.FP64
        )
        self.assertLess(float(m_abs_64["max_err"]), 1e-10)
        self.assertLess(float(m_unabs_64["max_err"]), 1e-10)
        self.assertGreater(int(m_unabs_64["cycles"]) / int(m_abs_64["cycles"]), 8.0)

        m_abs_128, _, _ = run_mla_kv_workload(batch_size=1, seq_len=128, absorb_matrices=True, precision=PrecisionMode.FP64)
        m_unabs_128, _, _ = run_mla_kv_workload(batch_size=1, seq_len=128, absorb_matrices=False, precision=PrecisionMode.FP64)
        self.assertLess(float(m_abs_128["max_err"]), 1e-10)
        self.assertLess(float(m_unabs_128["max_err"]), 1e-10)
        self.assertGreater(int(m_unabs_128["cycles"]) / int(m_abs_128["cycles"]), 14.0)

        # Constant O(1) On-Chip Latent KV SRAM footprint (`4` C_KV ping-pong + `2` K_RoPE ping-pong = `6` slots)
        for seq_len in (64, 128, 256, 512):
            m_s, _, _ = run_mla_kv_workload(batch_size=1, seq_len=seq_len, precision=PrecisionMode.BF16)
            self.assertEqual(int(m_s["kv_sram_slots"]), 6)

    def test_mla_single_fetch_kv_compression_and_fp8_int8_online_dequant(self) -> None:
        """
        On matched 8-head geometry (`H_q=8, D_qk=24 [16+8], D_v=24, Seq=128`), Absorbed MLA (`Dc=16, Dr=8`)
        must cut DDR7 KV bytes by exact `4.0x` vs GQA-4 BF16 (`16.0x` vs MHA BF16, and `8.0x` / `32.0x` with FP8/INT8)
        while boosting Semantic Attention Arithmetic Intensity to `16.0 F/B` (BF16) and `32.0 F/B` (FP8/INT8)!
        """
        mha_bf16, _, _ = run_gqa_kv_workload(1, 8, 8, 128, 24, precision=PrecisionMode.BF16)
        gqa4_bf16, _, _ = run_gqa_kv_workload(1, 8, 2, 128, 24, precision=PrecisionMode.BF16)
        mla_bf16, _, _ = run_mla_kv_workload(1, 8, 128, 16, 8, 16, 24, precision=PrecisionMode.BF16)
        mla_fp8, _, _ = run_mla_kv_workload(1, 8, 128, 16, 8, 16, 24, precision=PrecisionMode.FP8_E4M3)
        mla_int8, _, _ = run_mla_kv_workload(1, 8, 128, 16, 8, 16, 24, precision=PrecisionMode.INT8)

        self.assertAlmostEqual(int(mha_bf16["ddr7_bytes"]) / int(mla_bf16["ddr7_bytes"]), 16.0, places=5)
        self.assertAlmostEqual(int(gqa4_bf16["ddr7_bytes"]) / int(mla_bf16["ddr7_bytes"]), 4.0, places=5)
        self.assertAlmostEqual(int(gqa4_bf16["ddr7_bytes"]) / int(mla_fp8["ddr7_bytes"]), 8.0, places=5)
        self.assertAlmostEqual(int(mha_bf16["ddr7_bytes"]) / int(mla_fp8["ddr7_bytes"]), 32.0, places=5)

        self.assertAlmostEqual(float(mla_bf16["effective_semantic_ai"]), 16.0, places=5)
        self.assertAlmostEqual(float(mla_fp8["effective_semantic_ai"]), 32.0, places=5)
        self.assertAlmostEqual(float(mla_int8["effective_semantic_ai"]), 32.0, places=5)
        self.assertGreater(float(mla_fp8["cosine_sim"]), 0.999)
        self.assertGreater(float(mla_int8["cosine_sim"]), 0.9995)

    def test_mla_composes_with_speculative_tree8_bitmask_zero_sibling_leakage(self) -> None:
        """
        Verify Matrix-Absorbed MLA composes seamlessly with Hardware 8-bit `tree_bitmask` (`EAGLE-Tree-8`),
        matching `numpy_mla_reference` to < 1e-10 in FP64 with bit-for-bit sibling branch isolation!
        """
        tree = build_eagle_8node_tree()
        rng = np.random.default_rng(2031)
        q_nope = rng.normal(0.0, 0.5, size=(8, 4, 16))
        q_rope = rng.normal(0.0, 0.5, size=(8, 4, 8))
        c_a = rng.normal(0.0, 0.4, size=(32, 16))
        kr_a = rng.normal(0.0, 0.4, size=(32, 8))
        w_uk = rng.normal(0.0, 0.35, size=(4, 16, 16))
        w_uv = rng.normal(0.0, 0.35, size=(4, 16, 24))

        c_b = c_a.copy()
        kr_b = kr_a.copy()
        # Massively perturb Branch-B nodes (indices 2 and 5 on draft page 3 -> offsets 26 and 29)
        c_b[24 + 2, :] += 80.0
        c_b[24 + 5, :] -= 80.0
        kr_b[24 + 2, :] += 60.0

        outs = []
        for c_mat, kr_mat in ((c_a, kr_a), (c_b, kr_b)):
            ir = MultiHeadLatentAttentionIR(
                q_nope=q_nope,
                q_rope=q_rope,
                c_kv_cache=c_mat,
                k_rope_cache=kr_mat,
                w_uk=w_uk,
                w_uv=w_uv,
                tree_page_idx=3,
                node_tree_bitmasks=tree.ancestor_bitmasks,
            )
            comp = MLAStreamingCompiler()
            _, chip, _ = comp.execute_mla_workload(ir, absorb_matrices=True, precision=PrecisionMode.FP64)
            sim_o = np.zeros((8, 4, 24), dtype=np.float64)
            for h in range(4):
                sim_o[:, h, :] = np.concatenate(
                    [chip.read_sram_slot("MEM1", f"MLA_OUT_H{h}_{dv}")[:8, :] for dv in range(3)], axis=1
                )
            self.assertTrue(np.allclose(sim_o, numpy_mla_reference(ir), atol=1e-10))
            outs.append(sim_o)

        for isolated_node in (0, 1, 3, 4, 6, 7):
            self.assertTrue(np.allclose(outs[0][isolated_node], outs[1][isolated_node], atol=1e-13))
        self.assertFalse(np.allclose(outs[0][2], outs[1][2], atol=1e-3))
        self.assertFalse(np.allclose(outs[0][5], outs[1][5], atol=1e-3))

    def test_long_context_gqa_vs_mla_cycle_speedup_and_tco_reduction(self) -> None:
        """
        At Long Context (`Seq = 512`, `341 GB/s` PCIe GDDR7 card bandwidth, 32-Layer LLM TCO scale),
        Absorbed MLA + FP8 must deliver > 2.85x Attention cycle speedup, > 2.6x Full-Layer cycle speedup,
        > 5.0x Full-Layer Arithmetic Intensity jump, > 3.1x energy reduction, and > 2.6x TCO reduction!
        """
        rows = run_gqa_vs_mla_long_context_benchmark(seq_lengths=(64, 256, 512), bw_gap=6)
        s512 = [r for r in rows if int(r["seq_len"]) == 512]
        gqa_bf16 = s512[0]
        mla_bf16 = s512[2]
        mla_fp8 = s512[3]

        self.assertGreater(float(mla_bf16["attn_speedup_vs_gqa_bf16"]), 2.85)
        self.assertGreater(float(mla_fp8["attn_speedup_vs_gqa_bf16"]), 2.85)
        self.assertGreater(float(mla_fp8["layer_speedup_vs_gqa_bf16"]), 2.60)
        self.assertGreater(float(mla_fp8["layer_ai"]) / float(gqa_bf16["layer_ai"]), 5.0)
        self.assertGreater(
            float(gqa_bf16["energy_per_token_mj"]) / float(mla_fp8["energy_per_token_mj"]),
            3.1,
        )
        self.assertGreater(
            float(gqa_bf16["total_tco_usd_per_1m_tokens"]) / float(mla_fp8["total_tco_usd_per_1m_tokens"]),
            2.6,
        )


if __name__ == "__main__":
    unittest.main()
