"""Unit tests for 4D Hybrid Parallelism (TP × PP × CP × EP) Auto-Compiler Searcher & Pareto-Optimal Planner."""

from __future__ import annotations

import unittest

from lpu_ddr7.compiler.auto_parallel_4d import (
    AutoParallel4DPlanner,
    ClusterHardwareTopology,
    LLMWorkloadSpec,
)
from lpu_ddr7.profiler import run_auto_parallel_4d_benchmark
from lpu_ddr7.quantization import PrecisionMode


class TestAutoParallel4DParetoPlanner(unittest.TestCase):
    def test_4d_search_space_oom_pruning_and_exact_pareto_non_domination(self) -> None:
        """
        Verify exhaustive 4D `(TP, PP, CP, EP)` enumeration on the 64-LPU 2-Rack Pod:
        - Prunes `DDR7_OOM` plans (such as unsharded `GQA-4 BF16 CP=1` on 32K context),
        - Every plan on `pareto_frontier` is strictly non-dominated across `(TPOT, Throughput, TCO)`,
        - Every feasible plan NOT on `pareto_frontier` IS dominated by at least one Pareto plan!
        """
        planner = AutoParallel4DPlanner(topology=ClusterHardwareTopology())
        workload = LLMWorkloadSpec()
        res = planner.search_optimal_4d_plans(workload, tpot_sla_ms=2.0)

        self.assertGreater(int(res["total_enumerated"]), 1500)
        self.assertGreater(int(res["oom_rejected_count"]), 100)
        pareto = res["pareto_frontier"]
        all_feasible = res["all_feasible"]
        self.assertGreaterEqual(len(pareto), 3)

        # Verify naive GQA-4 BF16 without CP (PP=1, CP=1) triggers DDR7_OOM (> 32 GB/card)
        oom_cand = planner.evaluate_candidate(
            workload, tp=64, pp=1, cp=1, ep=4, attn_arch="gqa", precision="bf16", speculative_tree_k=1
        )
        self.assertFalse(oom_cand.feasible)
        self.assertIn("DDR7_OOM", oom_cand.reject_reason)

        eps = 1e-9
        # 1. No Pareto plan is dominated by any feasible plan
        for p in pareto:
            for q in all_feasible:
                if q.plan_id == p.plan_id:
                    continue
                dominates = (
                    q.tpot_latency_ms <= p.tpot_latency_ms + eps
                    and q.cluster_throughput_tok_s >= p.cluster_throughput_tok_s - eps
                    and q.tco_usd_per_1m_tokens <= p.tco_usd_per_1m_tokens + eps
                    and (
                        q.tpot_latency_ms < p.tpot_latency_ms - eps
                        or q.cluster_throughput_tok_s > p.cluster_throughput_tok_s + eps
                        or q.tco_usd_per_1m_tokens < p.tco_usd_per_1m_tokens - eps
                    )
                )
                self.assertFalse(dominates, f"Pareto plan {p.plan_id} dominated by {q.plan_id}")

        # 2. Every non-Pareto feasible plan IS dominated by at least one Pareto plan
        pareto_ids = {p.plan_id for p in pareto}
        for c in all_feasible:
            if c.plan_id in pareto_ids:
                continue
            is_dom = any(
                (
                    p.tpot_latency_ms <= c.tpot_latency_ms + eps
                    and p.cluster_throughput_tok_s >= c.cluster_throughput_tok_s - eps
                    and p.tco_usd_per_1m_tokens <= c.tco_usd_per_1m_tokens + eps
                    and (
                        p.tpot_latency_ms < c.tpot_latency_ms - eps
                        or p.cluster_throughput_tok_s > c.cluster_throughput_tok_s + eps
                        or p.tco_usd_per_1m_tokens < c.tco_usd_per_1m_tokens - eps
                    )
                )
                for p in pareto
            )
            self.assertTrue(is_dom, f"Non-Pareto plan {c.plan_id} was not dominated by Pareto set!")

    def test_hierarchy_aligned_4d_slashes_cross_rack_optical_bytes_and_tco(self) -> None:
        """
        Verify Rack-Aligned 4D plan (`TP=8` intra-board × `CP=4` intra-rack × `EP=32` intra-rack × `PP=2` cross-rack
        with Rail-Striping + MLA FP8 + Tree-8) cuts cross-rack optical traffic by > 300x vs `PP=1` cross-rack `CP/EP`,
        and slashes $/1M-token TCO by > 4.0x vs naive `TP=32 × PP=2 × CP=1 × EP=1` autoregressive baseline!
        """
        bench = run_auto_parallel_4d_benchmark()
        sla_plan = bench["recommended_sla_plan"]
        min_lat = bench["min_latency_plan"]
        min_tco = bench["min_tco_plan"]

        self.assertEqual(sla_plan.tp_tier, "intra-board")
        self.assertEqual(sla_plan.cp_tier, "intra-rack")
        self.assertEqual(sla_plan.ep_tier, "intra-rack")
        self.assertEqual(sla_plan.pp_tier, "inter-rack-optical")
        self.assertEqual(sla_plan.attn_arch, "mla")
        self.assertEqual(sla_plan.precision, "fp8_e4m3")

        # > 300x lower cross-rack optical C2C bytes than PP=1 cross-rack collectives!
        self.assertGreater(min_lat.optical_bytes_per_step / sla_plan.optical_bytes_per_step, 300.0)

        # Compare against naive non-EP cross-board TP=32 x PP=2 x CP=1 x EP=1 (AR1, BF16/FP8)
        naive_row = [r for r in bench["comparison_rows"] if "Naive Cross-Board TP" in r["role"]][0]
        self.assertGreater(float(naive_row["tco_usd"]) / min_tco.tco_usd_per_1m_tokens, 4.0)
        self.assertGreater(min_tco.cluster_throughput_tok_s / float(naive_row["throughput_tok_s"]), 4.0)

    def test_dense_128k_long_context_model_auto_constrains_ep1_and_high_cp(self) -> None:
        """
        On a pure Dense 128K Long-Context LLM (`num_routed_experts = 0`), the 4D planner must automatically
        restrict `EP = 1`, prune `CP = 1` OOM plans, and select `CP >= 4` with `MLA` on the Pareto frontier!
        """
        dense_128k = LLMWorkloadSpec(
            name="Dense-70B-128K",
            num_layers=32,
            d_model=4096,
            num_q_heads=32,
            num_kv_heads_gqa=8,
            d_latent_mla=512,
            d_shared_ffn=14336,
            num_routed_experts=0,
            top_k_experts=0,
            d_expert_ffn=0,
            context_len=131072,
            micro_batch_size=4,
            num_microbatches=8,
        )
        planner = AutoParallel4DPlanner(topology=ClusterHardwareTopology())
        res = planner.search_optimal_4d_plans(dense_128k, tpot_sla_ms=10.0)
        best = res["min_tco_plan"]
        self.assertEqual(best.ep, 1)
        self.assertGreaterEqual(best.cp, 4)
        self.assertEqual(best.attn_arch, "mla")

    def test_4d_building_blocks_cycle_accurate_cluster_verification(self) -> None:
        """
        Verify scaled 4D building blocks (`CP` Latent-Space MLA Ring, `TP × PP` Rail-Striped Pod,
        and `EP` Sparse MoE All-to-All) execute hazard-free on `LPUClusterSimulator` to < 1e-10 in FP64!
        """
        ver = AutoParallel4DPlanner.verify_4d_building_blocks_on_cluster_simulator(
            tp=2, pp=2, cp=2, ep=4, precision=PrecisionMode.FP64
        )
        self.assertLess(float(ver["cp_max_err"]), 1e-10)
        self.assertLess(float(ver["tp_pp_max_err"]), 1e-10)
        self.assertLess(float(ver["ep_moe_max_err"]), 1e-10)
        self.assertGreater(int(ver["cp_cycles"]), 0)
        self.assertGreater(int(ver["tp_pp_cycles"]), 0)
        self.assertGreater(int(ver["ep_moe_cycles"]), 0)


if __name__ == "__main__":
    unittest.main()
