"""Unit tests for Multi-Chip Context Parallelism (Ring / Striped Attention C2C Online Softmax) + Paged DDR7 MLA."""

from __future__ import annotations

import dataclasses
import unittest
import numpy as np

from lpu_ddr7.compiler.attention import GroupedQueryAttentionIR
from lpu_ddr7.compiler.context_parallel import ContextParallelMLACompiler
from lpu_ddr7.compiler.mla import MultiHeadLatentAttentionIR
from lpu_ddr7.config import C2CConfig, DDR7Config
from lpu_ddr7.profiler import (
    run_context_parallel_causal_prefill_benchmark,
    run_context_parallel_decode_scaling_benchmark,
)
from lpu_ddr7.quantization import PrecisionMode


class TestContextParallelRingStripedMLA(unittest.TestCase):
    def test_cp_mla_decode_1_2_4_8_exact_fp64_and_latent_c2c_saving(self) -> None:
        """
        Across `CP = 1, 2, 4, 8` lockstep LPUs, MLA Latent-Space C2C Online LogSumExp (`(m, l, u_lat)`)
        reduction must match single-chip `numpy_mla_reference` to < 1e-10 in FP64 (for both `striped` and `block`
        partitions), divide per-chip DDR7 bytes by exact `CP`, and transfer fewer C2C bytes than GQA-4 Output-Space CP!
        """
        rng = np.random.default_rng(301)
        mla_ir = MultiHeadLatentAttentionIR(
            q_nope=rng.normal(0.0, 0.5, size=(1, 8, 16)),
            q_rope=rng.normal(0.0, 0.5, size=(1, 8, 8)),
            c_kv_cache=rng.normal(0.0, 0.4, size=(256, 16)),
            k_rope_cache=rng.normal(0.0, 0.4, size=(256, 8)),
            w_uk=rng.normal(0.0, 0.35, size=(8, 16, 16)),
            w_uv=rng.normal(0.0, 0.35, size=(8, 16, 24)),
        )
        gqa_ir = GroupedQueryAttentionIR(
            q=rng.normal(0.0, 0.5, size=(1, 8, 24)),
            k_cache=rng.normal(0.0, 0.4, size=(256, 2, 24)),
            v_cache=rng.normal(0.0, 0.4, size=(256, 2, 24)),
        )

        m1, _, _ = ContextParallelMLACompiler(1).compile_and_run_cp_decode(mla_ir=mla_ir, precision=PrecisionMode.FP64)
        self.assertLess(float(m1["max_err"]), 1e-10)
        base_ddr7 = int(m1["per_chip_ddr7_bytes"])

        for cp in (2, 4, 8):
            comp = ContextParallelMLACompiler(cp, c2c_cfg=C2CConfig(hop_latency=12))
            m_str, _, _ = comp.compile_and_run_cp_decode(mla_ir=mla_ir, partition="striped", precision=PrecisionMode.FP64)
            m_blk, _, _ = comp.compile_and_run_cp_decode(mla_ir=mla_ir, partition="block", precision=PrecisionMode.FP64)
            m_fp8, _, _ = comp.compile_and_run_cp_decode(mla_ir=mla_ir, partition="striped", precision=PrecisionMode.FP8_E4M3)
            g_fp64, _, _ = comp.compile_and_run_cp_decode(gqa_ir=gqa_ir, partition="striped", precision=PrecisionMode.FP64)

            self.assertLess(float(m_str["max_err"]), 1e-10)
            self.assertLess(float(m_blk["max_err"]), 1e-10)
            self.assertLess(float(g_fp64["max_err"]), 1e-10)
            self.assertGreater(float(m_fp8["cosine_sim"]), 0.999)
            self.assertEqual(int(m_str["per_chip_ddr7_bytes"]) * cp, base_ddr7)
            # Latent-space C2C reduction (`D_c=16`) transmits strictly fewer C2C bytes than Output-space (`D_v=24`)!
            self.assertLess(int(m_str["c2c_total_bytes"]), int(g_fp64["c2c_total_bytes"]))

    def test_striped_ring_beats_block_ring_causal_prefill_and_matches_fp64(self) -> None:
        """
        On `CP = 4` lockstep LPUs running Causal MLA Prefill (`Seq = 128`, `16` pages), both `block_ring`
        and `striped_ring` must match single-chip causal FP64 reference to < 1e-10, while `striped_ring`
        slashes causal load imbalance (`1.71x -> 1.18x`), cuts max-chip hotspot DDR7 bytes by > 1.4x,
        and finishes strictly faster in global lockstep cycles!
        """
        rng = np.random.default_rng(404)
        gap = 6
        ddr7_341 = dataclasses.replace(DDR7Config(), t_ccd_s=gap, t_ccd_l=gap + 2, ref_period=400 + gap * 30)
        ir = MultiHeadLatentAttentionIR(
            q_nope=rng.normal(0.0, 0.5, size=(128, 2, 16)),
            q_rope=rng.normal(0.0, 0.5, size=(128, 2, 8)),
            c_kv_cache=rng.normal(0.0, 0.4, size=(128, 16)),
            k_rope_cache=rng.normal(0.0, 0.4, size=(128, 8)),
            w_uk=rng.normal(0.0, 0.35, size=(2, 16, 16)),
            w_uv=rng.normal(0.0, 0.35, size=(2, 16, 24)),
            causal=True,
        )
        comp4 = ContextParallelMLACompiler(4, ddr7_cfg=ddr7_341, c2c_cfg=C2CConfig(hop_latency=12))
        blk_m, _, _ = comp4.compile_and_run_cp_causal_prefill(ir, partition_mode="block_ring", precision=PrecisionMode.FP64)
        str_m, _, _ = comp4.compile_and_run_cp_causal_prefill(ir, partition_mode="striped_ring", precision=PrecisionMode.FP64)

        self.assertLess(float(blk_m["max_err"]), 1e-10)
        self.assertLess(float(str_m["max_err"]), 1e-10)
        self.assertGreater(float(blk_m["load_imbalance_ratio"]), 1.65)
        self.assertLess(float(str_m["load_imbalance_ratio"]), 1.20)
        self.assertGreater(int(blk_m["max_chip_ddr7_bytes"]) / int(str_m["max_chip_ddr7_bytes"]), 1.40)
        self.assertLess(int(str_m["cycles"]), int(blk_m["cycles"]))

    def test_cp_decode_strong_and_weak_scaling_benchmarks(self) -> None:
        """
        Verify `Seq = 1024` strong scaling across `CP = 1..8` achieves > 4.8x self-speedup (> 15x vs single-card GQA-4 BF16),
        and weak scaling (`128` tokens/chip -> `Seq = 128..1024`) maintains > 80% efficiency!
        """
        strong_rows = run_context_parallel_decode_scaling_benchmark(seq_len=1024, cp_degrees=(1, 2, 4, 8), bw_gap=6)
        r_cp8 = strong_rows[-1]
        self.assertGreater(float(r_cp8["mla_self_speedup"]), 4.8)
        self.assertGreater(float(r_cp8["speedup_vs_gqa_cp1"]), 15.0)
        self.assertEqual(int(strong_rows[0]["gqa_per_chip_ddr7_bytes"]) // int(r_cp8["mla_per_chip_ddr7_bytes"]), 64)

        # Weak scaling: fixed 128 tokens/chip across CP=1 (Seq=128) -> CP=8 (Seq=1024)
        rng = np.random.default_rng(505)
        gap = 6
        ddr7_341 = dataclasses.replace(DDR7Config(), t_ccd_s=gap, t_ccd_l=gap + 2, ref_period=400 + gap * 30)
        weak_cycles = []
        for cp in (1, 8):
            s_len = 128 * cp
            w_ir = MultiHeadLatentAttentionIR(
                q_nope=rng.normal(0.0, 0.5, size=(1, 8, 16)),
                q_rope=rng.normal(0.0, 0.5, size=(1, 8, 8)),
                c_kv_cache=rng.normal(0.0, 0.4, size=(s_len, 16)),
                k_rope_cache=rng.normal(0.0, 0.4, size=(s_len, 8)),
                w_uk=rng.normal(0.0, 0.35, size=(8, 16, 16)),
                w_uv=rng.normal(0.0, 0.35, size=(8, 16, 24)),
            )
            wm, _, _ = ContextParallelMLACompiler(
                cp, ddr7_cfg=ddr7_341, c2c_cfg=C2CConfig(hop_latency=12)
            ).compile_and_run_cp_decode(mla_ir=w_ir, precision=PrecisionMode.FP8_E4M3)
            weak_cycles.append(int(wm["cycles"]))
        weak_eff = weak_cycles[0] / weak_cycles[1]
        self.assertGreater(weak_eff, 0.85)

    def test_causal_prefill_256_benchmark_speedup(self) -> None:
        """At `Seq = 256` (`32` pages, `CP = 4`), `Striped-Ring` achieves > 2.75x over `CP = 1` and > 1.35x over `Block-Ring`."""
        pref_rows = run_context_parallel_causal_prefill_benchmark(seq_len=256, cp_degree=4, num_q_heads=1, bw_gap=6)
        cp1_c = int(pref_rows[0]["cycles"])
        blk_c = int(pref_rows[1]["cycles"])
        str_c = int(pref_rows[2]["cycles"])
        self.assertGreater(cp1_c / str_c, 2.75)
        self.assertGreater(blk_c / str_c, 1.35)


if __name__ == "__main__":
    unittest.main()
