#!/usr/bin/env python3
"""Run Multi-Chip Context Parallelism (Ring Attention / Striped Attention C2C LSE) + Paged DDR7 MLA benchmarks."""

from lpu_ddr7.cli import cmd_bench


def main() -> None:
    cmd_bench("cp")


if __name__ == "__main__":
    main()
