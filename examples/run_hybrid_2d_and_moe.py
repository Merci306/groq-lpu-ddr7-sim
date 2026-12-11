#!/usr/bin/env python3
"""Run 2D Hybrid Parallelism (Intra-Board TP × Inter-Rack PP) & MoE Deterministic C2C All-to-All benchmarks."""

from lpu_ddr7.cli import cmd_bench
from lpu_ddr7.profiler import format_ascii_gantt, run_moe_workload
from lpu_ddr7.quantization import PrecisionMode


def main() -> None:
    cmd_bench("hybrid")
    cmd_bench("moe")
    print()
    m_moe, cl_moe, _ = run_moe_workload(
        ep_degree=4,
        experts_per_rank=2,
        local_batch=3,
        skew_hot_expert_prob=1.0,
        dispatch_mode="exact_sparse_alltoall",
        precision=PrecisionMode.BF16,
    )
    print(
        f"[MoE EP=4 Rank #0 Timeline | Exact Sparse All-to-All] Total={m_moe['cycles']} cyc | "
        f"ActiveExperts={m_moe['active_experts']}/{m_moe['num_experts']} | C2C={m_moe['c2c_alltoall_bytes']} B\n"
    )
    print(format_ascii_gantt(cl_moe.chips[0], include_c2c=True))


if __name__ == "__main__":
    main()
