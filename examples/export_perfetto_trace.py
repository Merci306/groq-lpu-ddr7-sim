#!/usr/bin/env python3
"""Example 2: Export a cycle-accurate Perfetto / Chrome Trace JSON timeline."""

from pathlib import Path
from lpu_ddr7.profiler import export_perfetto_trace, run_swiglu_workload


def main() -> None:
    metrics, chip, _ = run_swiglu_workload(batch_size=8, opt_level=2)
    out_file = export_perfetto_trace(chip, Path("outputs/swiglu_b8_o2.trace.json"))
    print(f"Completed in {metrics['cycles']} cycles (max_err={metrics['max_err']:.2e}).")
    print(f"Open {out_file} in https://ui.perfetto.dev or chrome://tracing to inspect cycle waves.")


if __name__ == "__main__":
    main()
