#!/usr/bin/env python3
"""Example 1: Run SwiGLU LLM inference benchmarks across Batch=1/8 and -O0/-O2."""

from lpu_ddr7.cli import cmd_bench
from lpu_ddr7.profiler import format_ascii_gantt, run_swiglu_workload


def main() -> None:
    cmd_bench()
    print()
    _, chip, _ = run_swiglu_workload(batch_size=8, opt_level=2)
    print(format_ascii_gantt(chip))


if __name__ == "__main__":
    main()
