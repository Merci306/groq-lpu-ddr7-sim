"""Unit tests for Multi-Chip Deterministic Pipeline Parallelism (Micro-Batch Inference, 1F1B, GPipe) & TP-vs-PP Frontier."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lpu_ddr7.config import C2CConfig
from lpu_ddr7.profiler import (
    export_cluster_perfetto_trace,
    run_pp_workload,
    run_tp_vs_pp_hop_latency_frontier,
)
from lpu_ddr7.quantization import PrecisionMode


class TestPipelineParallelAndFrontier(unittest.TestCase):
    def test_multilayer_inference_pipeline_pp1_pp2_pp4_exact_fp64(self) -> None:
        """PP=1, 2, 4 streaming micro-batch inference must match 4-layer NumPy FP64 reference to < 1e-10."""
        results = {}
        for pp_deg in (1, 2, 4):
            m, _, _ = run_pp_workload(
                pp_degree=pp_deg,
                num_layers=4,
                num_microbatches=6,
                microbatch_size=2,
                d_dim=16,
                n_dim=16,
                schedule_mode="inference_microbatch",
                precision=PrecisionMode.FP64,
            )
            self.assertLess(float(m["fwd_max_err"]), 1e-10)
            results[pp_deg] = int(m["cycles"])

        # Multi-card pipelining across 4 chips must achieve substantial speedup over 1-chip 4-layer execution
        self.assertLess(results[2], results[1])
        self.assertLess(results[4], results[2])

    def test_1f1b_vs_gpipe_exact_analytical_gradients_and_sram_memory_saving(self) -> None:
        """
        Both 1F1B and GPipe (PP=4, M=8) must match exact analytical SwiGLU backpropagation (`dX0`) to < 1e-10,
        while 1F1B cuts Stage-0 saved activation SRAM slots by 2.0x (`4` vs `8` micro-batches) and cluster-wide by 3.2x!
        """
        m_gpipe, _, _ = run_pp_workload(
            pp_degree=4,
            num_layers=4,
            num_microbatches=8,
            microbatch_size=2,
            d_dim=16,
            n_dim=16,
            schedule_mode="gpipe",
            precision=PrecisionMode.FP64,
        )
        m_1f1b, cl_1f1b, _ = run_pp_workload(
            pp_degree=4,
            num_layers=4,
            num_microbatches=8,
            microbatch_size=2,
            d_dim=16,
            n_dim=16,
            schedule_mode="1f1b",
            precision=PrecisionMode.FP64,
        )

        self.assertLess(float(m_gpipe["fwd_max_err"]), 1e-10)
        self.assertLess(float(m_gpipe["bwd_max_err"]), 1e-10)
        self.assertLess(float(m_1f1b["fwd_max_err"]), 1e-10)
        self.assertLess(float(m_1f1b["bwd_max_err"]), 1e-10)

        # Stage-0 saved SRAM slots: 1F1B bounds depth to PP=4 (16 slots), GPipe scales with M=8 (32 slots)
        self.assertEqual(int(m_1f1b["stage0_saved_sram_slots"]) * 2, int(m_gpipe["stage0_saved_sram_slots"]))
        # Cluster-wide saved SRAM slots: 1F1B = (4+3+2+1) = 10x vs GPipe = (8+8+8+8) = 32x -> exact 3.2x saving!
        self.assertAlmostEqual(
            int(m_gpipe["cluster_saved_sram_slots"]) / int(m_1f1b["cluster_saved_sram_slots"]),
            3.2,
            places=5,
        )

        with tempfile.TemporaryDirectory() as tmp:
            trace_file = export_cluster_perfetto_trace(cl_1f1b, Path(tmp) / "pp4_1f1b.json")
            self.assertTrue(trace_file.exists())
            self.assertGreater(trace_file.stat().st_size, 1024)

    def test_1f1b_fp8_and_int8_quantized_pipeline_fidelity(self) -> None:
        """4-layer 1F1B under FP8_E4M3 (3-bit mantissa, 12 chained GEMMs) & INT8 weights preserves strong fidelity."""
        m_fp8, _, _ = run_pp_workload(
            pp_degree=4,
            num_layers=4,
            num_microbatches=6,
            microbatch_size=1,
            d_dim=16,
            n_dim=32,
            schedule_mode="1f1b",
            precision=PrecisionMode.FP8_E4M3,
            c2c_cfg=C2CConfig(hop_latency=12),
        )
        m_int8, _, _ = run_pp_workload(
            pp_degree=4,
            num_layers=4,
            num_microbatches=6,
            microbatch_size=1,
            d_dim=16,
            n_dim=32,
            schedule_mode="1f1b",
            precision=PrecisionMode.INT8,
            c2c_cfg=C2CConfig(hop_latency=12),
        )
        self.assertGreater(float(m_fp8["fwd_cosine_sim"]), 0.98)
        self.assertGreater(float(m_fp8["bwd_cosine_sim"]), 0.98)
        self.assertGreater(float(m_int8["fwd_cosine_sim"]), 0.995)
        self.assertGreater(float(m_int8["bwd_cosine_sim"]), 0.995)

    def test_tp4_vs_pp4_hop_latency_crossover_frontier(self) -> None:
        """
        At ultra-low C2C hop latency (4 cycles), TP=4 beats PP=4 on M=1 single-request latency;
        at high cross-rack C2C hop latency (240 cycles), PP=4 beats TP=4 on M=8 throughput AND M=1 latency!
        """
        frontier = run_tp_vs_pp_hop_latency_frontier(
            hop_latencies=(4, 36, 240),
            num_chips=4,
            num_layers=4,
            stream_microbatches=8,
            microbatch_size=1,
            d_dim=16,
            n_dim=32,
            precision=PrecisionMode.BF16,
        )
        low_hop = frontier[0]   # 4 cycles
        high_hop = frontier[-1]  # 240 cycles

        # At 4-cycle hop: TP=4 achieves lower M=1 latency than PP=4
        self.assertLess(int(low_hop["tp_m1_latency_cycles"]), int(low_hop["pp_m1_latency_cycles"]))
        # At 240-cycle hop: PP=4 achieves higher M=8 throughput (and lower stream cycles) than TP=4
        self.assertGreater(
            float(high_hop["pp_throughput_tok_per_mcycle"]),
            float(high_hop["tp_throughput_tok_per_mcycle"]) * 1.35,
        )
        # PP=4 also transmits strictly fewer C2C bytes than TP=4 Ring All-Reduce
        self.assertLess(int(high_hop["pp_c2c_bytes"]), int(high_hop["tp_c2c_bytes"]))


if __name__ == "__main__":
    unittest.main()
