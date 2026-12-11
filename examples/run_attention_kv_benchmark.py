#!/usr/bin/env python3
"""Example 3: Benchmark Paged Off-Chip DDR7 KV-Cache Self-Attention across sequence lengths."""

from lpu_ddr7.cli import cmd_bench
from lpu_ddr7.profiler import format_ascii_gantt, run_attention_kv_workload


def main() -> None:
    cmd_bench("attention")
    print()
    _, chip, _ = run_attention_kv_workload(batch_size=8, seq_len=64, head_dim=16, opt_level=2, causal=True)
    print(format_ascii_gantt(chip, start_cycle=30))


if __name__ == "__main__":
    main()
