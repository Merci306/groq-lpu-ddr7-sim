#!/usr/bin/env python3
"""Example 5: Sweep off-chip DDR7 bandwidth to reveal the BF16 vs FP8_E4M3 / INT8 Roofline Ridge Point."""

from lpu_ddr7.cli import cmd_bench
from lpu_ddr7.profiler import format_ascii_gantt, run_gqa_kv_workload
from lpu_ddr7.quantization import PrecisionMode


def main() -> None:
    cmd_bench("quant")
    print()
    _, chip, _ = run_gqa_kv_workload(
        batch_size=1, num_q_heads=8, num_kv_heads=2, seq_len=64, head_dim=16, precision=PrecisionMode.FP8_E4M3
    )
    print(format_ascii_gantt(chip, start_cycle=75))


if __name__ == "__main__":
    main()
