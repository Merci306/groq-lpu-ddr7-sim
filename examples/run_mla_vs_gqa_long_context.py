#!/usr/bin/env python3
"""Run Long-Context GQA-4 vs MLA (Matrix Absorption + Off-Chip DDR7 Low-Rank Latent KV) Roofline & TCO benchmarks."""

from lpu_ddr7.cli import cmd_bench
from lpu_ddr7.profiler import run_mla_kv_workload
from lpu_ddr7.quantization import PrecisionMode


def main() -> None:
    m_abs, _, _ = run_mla_kv_workload(seq_len=128, absorb_matrices=True, precision=PrecisionMode.BF16)
    m_unabs, _, _ = run_mla_kv_workload(seq_len=128, absorb_matrices=False, precision=PrecisionMode.BF16)
    print(
        f"[Ablation @ Seq=128] Unabsorbed Explicit Decompression = {m_unabs['cycles']} cyc vs "
        f"Matrix-Absorbed + 8-Head Folding + Single-Fetch Dual-Use = {m_abs['cycles']} cyc "
        f"({m_unabs['cycles'] / m_abs['cycles']:.2f}x Compiler Absorption Speedup!)"
    )
    cmd_bench("mla")


if __name__ == "__main__":
    main()
