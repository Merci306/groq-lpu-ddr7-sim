#!/usr/bin/env python3
"""Run Multi-Card Pipeline Parallel (1F1B vs GPipe), TP-vs-PP Hop-Latency Frontier, and PD Disaggregation benchmarks."""

from lpu_ddr7.cli import cmd_bench
from lpu_ddr7.profiler import format_ascii_gantt, run_pp_workload
from lpu_ddr7.quantization import PrecisionMode


def main() -> None:
    cmd_bench("pp")
    cmd_bench("pd")
    print()
    m_1f1b, cluster, _ = run_pp_workload(
        pp_degree=4, num_layers=4, num_microbatches=8, schedule_mode="1f1b", precision=PrecisionMode.BF16
    )
    print(
        f"[PP=4 1F1B Rank #0 Timeline] Total={m_1f1b['cycles']} cyc | "
        f"Stage0 SavedSRAM={m_1f1b['stage0_saved_sram_slots']} slots | C2C={m_1f1b['c2c_total_bytes']} B\n"
    )
    print(format_ascii_gantt(cluster.chips[0], include_c2c=True))


if __name__ == "__main__":
    main()
