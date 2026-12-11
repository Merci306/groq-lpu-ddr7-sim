#!/usr/bin/env python3
"""Example 6: Multi-Chip C2C Deterministic Ring & Tensor Parallel Strong Scaling (TP = 1, 2, 4, 8)."""

from lpu_ddr7.cli import cmd_bench
from lpu_ddr7.profiler import format_ascii_gantt, run_tp_swiglu_workload
from lpu_ddr7.quantization import PrecisionMode


def main() -> None:
    cmd_bench("tp")
    print()
    _, cluster, _ = run_tp_swiglu_workload(
        tp_degree=4, batch_size=1, precision=PrecisionMode.BF16, allreduce_mode="ring_stream_overlap"
    )
    print(format_ascii_gantt(cluster.chips[0], include_c2c=True))


if __name__ == "__main__":
    main()
