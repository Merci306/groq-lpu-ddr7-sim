#!/usr/bin/env python3
"""Run 4D Hybrid Parallelism (TP x PP x CP x EP) Auto-Compiler Searcher & Pareto-Optimal Cluster Planner."""

from lpu_ddr7.cli import cmd_bench
from lpu_ddr7.compiler.auto_parallel_4d import AutoParallel4DPlanner
from lpu_ddr7.quantization import PrecisionMode


def main() -> None:
    cmd_bench("auto4d")
    ver = AutoParallel4DPlanner.verify_4d_building_blocks_on_cluster_simulator(
        tp=2, pp=2, cp=2, ep=4, precision=PrecisionMode.FP64
    )
    print(f"\n[Hardware Verification on LPUClusterSimulator (FP64)] {ver}")


if __name__ == "__main__":
    main()
