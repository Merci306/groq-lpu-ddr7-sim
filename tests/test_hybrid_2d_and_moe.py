"""Unit tests for 2D Hybrid Parallelism (Intra-Board TP × Inter-Rack PP) & MoE Deterministic C2C All-to-All Routing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lpu_ddr7.profiler import (
    export_cluster_perfetto_trace,
    run_hybrid_2d_pod_sweep,
    run_hybrid_2d_workload,
    run_moe_workload,
)
from lpu_ddr7.quantization import PrecisionMode


class TestHybrid2DAndMoEAllToAll(unittest.TestCase):
    def test_2d_hybrid_all_factorizations_exact_fp64_and_pod_optimality(self) -> None:
        """
        On an 8-LPU 2-Board Hierarchical Pod (4 LPUs/board, intra_hop=8 cyc, inter_hop=160 cyc),
        every factorization `(8x1, 4x2, 2x4, 1x8)` must match 8-layer NumPy FP64 reference to < 1e-10,
        and board-aligned 2D Hybrid `TP=4 × PP=2` must beat BOTH pure `TP=8` and pure `PP=8`!
        """
        for tp_d, pp_d in ((8, 1), (4, 2), (2, 4), (1, 8)):
            m_fp64, _, _ = run_hybrid_2d_workload(
                tp_degree=tp_d,
                pp_degree=pp_d,
                num_layers=8,
                num_microbatches=4,
                d_dim=32,
                n_dim=64,
                intra_group_size=4,
                intra_hop_latency=8,
                inter_hop_latency=160,
                rail_striped=True,
                precision=PrecisionMode.FP64,
            )
            self.assertLess(float(m_fp64["max_err"]), 1e-10)

        sweep = run_hybrid_2d_pod_sweep(
            intra_hop_latency=8, inter_hop_latency=160, intra_group_size=4, num_layers=8, num_microbatches=8
        )
        by_cfg = {(int(r["tp_degree"]), int(r["pp_degree"]), bool(r["rail_striped"])): r for r in sweep}
        pure_tp8 = by_cfg[(8, 1, False)]
        pure_pp8 = by_cfg[(1, 8, False)]
        hyb_4x2 = by_cfg[(4, 2, True)]

        # Board-aligned 2D Hybrid (TP=4 x PP=2) beats BOTH pure TP=8 and pure PP=8 on M=8 streaming throughput AND latency!
        self.assertGreater(float(hyb_4x2["throughput_tok_per_mcycle"]), float(pure_tp8["throughput_tok_per_mcycle"]) * 1.5)
        self.assertGreater(float(hyb_4x2["throughput_tok_per_mcycle"]), float(pure_pp8["throughput_tok_per_mcycle"]) * 1.15)
        self.assertLess(int(hyb_4x2["first_mb_latency_cycles"]), int(pure_tp8["first_mb_latency_cycles"]))
        self.assertLess(int(hyb_4x2["first_mb_latency_cycles"]), int(pure_pp8["first_mb_latency_cycles"]))

    def test_rail_striped_optical_handoff_saves_4x_inter_rack_bytes(self) -> None:
        """Rail-Striped cross-rack activation handoff on TP=4 × PP=2 cuts inter-rack optical C2C bytes by exact 4.0x!"""
        m_unstriped, _, _ = run_hybrid_2d_workload(
            tp_degree=4, pp_degree=2, num_layers=4, num_microbatches=6, d_dim=32, n_dim=64,
            intra_group_size=4, intra_hop_latency=8, inter_hop_latency=160, rail_striped=False, precision=PrecisionMode.BF16,
        )
        m_striped, _, _ = run_hybrid_2d_workload(
            tp_degree=4, pp_degree=2, num_layers=4, num_microbatches=6, d_dim=32, n_dim=64,
            intra_group_size=4, intra_hop_latency=8, inter_hop_latency=160, rail_striped=True, precision=PrecisionMode.BF16,
        )
        self.assertEqual(int(m_unstriped["inter_rack_c2c_bytes"]), int(m_striped["inter_rack_c2c_bytes"]) * 4)

    def test_moe_exact_sparse_vs_capacity_padded_fp64_and_inactive_ddr7_skipping(self) -> None:
        """
        Both `exact_sparse_alltoall` and `capacity_padded_static` must match `numpy_moe_reference` to < 1e-10 in FP64;
        under skewed hot-expert routing, exact sparse scheduling skips inactive off-chip DDR7 expert weights and reduces cycles & C2C bytes.
        """
        for skew in (0.0, 1.0):
            m_pad, _, _ = run_moe_workload(
                ep_degree=4, experts_per_rank=2, local_batch=3, top_k=2,
                skew_hot_expert_prob=skew, dispatch_mode="capacity_padded_static", precision=PrecisionMode.FP64,
            )
            m_exact, _, _ = run_moe_workload(
                ep_degree=4, experts_per_rank=2, local_batch=3, top_k=2,
                skew_hot_expert_prob=skew, dispatch_mode="exact_sparse_alltoall", precision=PrecisionMode.FP64,
            )
            self.assertLess(float(m_pad["max_err"]), 1e-10)
            self.assertLess(float(m_exact["max_err"]), 1e-10)

            if skew > 0.5:
                # Skewed traffic leaves tail experts inactive -> fewer active experts, fewer DDR7 bytes, fewer C2C bytes, faster execution!
                self.assertGreater(int(m_exact["skipped_experts"]), 0)
                self.assertLess(int(m_exact["cluster_ddr7_bytes"]), int(m_pad["cluster_ddr7_bytes"]))
                self.assertLess(int(m_exact["c2c_alltoall_bytes"]), int(m_pad["c2c_alltoall_bytes"]))
                self.assertLess(int(m_exact["cycles"]), int(m_pad["cycles"]))

    def test_moe_fp8_quantized_online_dequant_and_perfetto_trace(self) -> None:
        """FP8_E4M3 quantized MoE experts + fused VXM router gate scaling + C2C RECV_ACC combine achieves > 0.995 CosSim."""
        m_fp8, cl_fp8, _ = run_moe_workload(
            ep_degree=4, experts_per_rank=2, local_batch=4, top_k=2,
            skew_hot_expert_prob=0.5, dispatch_mode="exact_sparse_alltoall", precision=PrecisionMode.FP8_E4M3,
        )
        self.assertGreater(float(m_fp8["cosine_sim"]), 0.995)

        with tempfile.TemporaryDirectory() as tmp:
            t_path = export_cluster_perfetto_trace(cl_fp8, Path(tmp) / "moe_ep4_fp8.json")
            self.assertTrue(t_path.exists())
            self.assertGreater(t_path.stat().st_size, 1024)


if __name__ == "__main__":
    unittest.main()
