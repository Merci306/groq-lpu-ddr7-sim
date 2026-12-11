#!/usr/bin/env python3
"""Example 4: Compare MHA vs GQA-2, GQA-4, and GQA-8/MQA Roofline arithmetic intensity & cycle speedup."""

from lpu_ddr7.cli import cmd_bench
from lpu_ddr7.profiler import format_ascii_gantt, run_gqa_kv_workload


def main() -> None:
    cmd_bench("gqa")
    print()
    _, chip, _ = run_gqa_kv_workload(batch_size=1, num_q_heads=8, num_kv_heads=2, seq_len=64, head_dim=16, opt_level=2)
    print(format_ascii_gantt(chip, start_cycle=105))


if __name__ == "__main__":
    main()
