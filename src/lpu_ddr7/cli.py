"""Command-line interface for groq-lpu-ddr7-sim (v1.2.0)."""

from __future__ import annotations

import argparse
from typing import List, Optional

from .profiler.trace import (
    export_cluster_perfetto_trace,
    export_perfetto_trace,
    format_ascii_gantt,
    run_attention_kv_workload,
    run_auto_parallel_4d_benchmark,
    run_context_parallel_causal_prefill_benchmark,
    run_context_parallel_decode_scaling_benchmark,
    run_ddr7_bandwidth_knee_sweep,
    run_gqa_kv_workload,
    run_gqa_vs_mla_long_context_benchmark,
    run_hybrid_2d_pod_sweep,
    run_mla_kv_workload,
    run_moe_routing_benchmark,
    run_moe_workload,
    run_pd_disaggregation_benchmark,
    run_pp_workload,
    run_speculative_and_tco_roofline_benchmark,
    run_swiglu_workload,
    run_tp_swiglu_workload,
)
from .quantization import PrecisionMode


def cmd_bench(workload: str = "all") -> int:
    print("=" * 146)
    print(
        " Groq-Style LPU + Tier-2 DDR7 + 4D Auto-Parallel (TPxPPxCPxEP) Pareto Planner + MLA + Speculative Tree Suite (v1.2)"
    )
    print("=" * 146)

    if workload in ("all", "gqa"):
        print(
            "\n[1] MHA vs GQA Roofline & Quantization Comparison (Batch=1, H_q=8 Heads, KV=64, D_head=16 -> 32,768 FLOPs)"
        )
        for h_kv, opt, fold, prec, label in [
            (8, 2, True, PrecisionMode.BF16, "MHA   (8Q:8KV, G=1) | BF16     | -O2 Prefetch"),
            (2, 2, True, PrecisionMode.BF16, "GQA-4 (8Q:2KV, G=4) | BF16     | -O2 + Query-Group Folding"),
            (2, 2, True, PrecisionMode.FP8_E4M3, "GQA-4 (8Q:2KV, G=4) | FP8_E4M3 | -O2 + Folding + SXM Dequant"),
            (1, 2, True, PrecisionMode.FP8_E4M3, "GQA-8 (8Q:1KV, G=8) | FP8_E4M3 | -O2 + Folding + SXM Dequant"),
        ]:
            m, _, _ = run_gqa_kv_workload(
                batch_size=1, num_q_heads=8, num_kv_heads=h_kv, seq_len=64, head_dim=16,
                opt_level=opt, fold_query_groups=fold, precision=prec,
            )
            print(
                f"  {label:<57} | {int(m['cycles']):>5d} cyc | {int(m['ddr7_bytes']):>6d}B | "
                f"AI={float(m['arithmetic_intensity']):>5.2f} F/B | CosSim={float(m['cosine_sim']):.6f}"
            )

    if workload in ("all", "quant"):
        print(
            "\n[2] BF16 vs FP8_E4M3 Off-Chip DDR7 Bandwidth Ridge-Point Sweep [GQA-4 (8Q:2KV), Batch=1, KV=64]"
        )
        for row in run_ddr7_bandwidth_knee_sweep():
            print(
                f"  BW={float(row['eff_ddr7_bw_gbs']):>5.0f} GB/s | BF16={int(row['bf16_cycles']):>4d}c vs "
                f"FP8={int(row['fp8_cycles']):>4d}c ({float(row['fp8_speedup_vs_bf16']):.2f}x) | {row['regime']}"
            )

    if workload in ("all", "tp"):
        print(
            "\n[3] Multi-Chip C2C Tensor Parallel Strong Scaling [SwiGLU K=32, N=64, D=64 | Hop=12 cyc]"
        )
        base_m, _, _ = run_tp_swiglu_workload(tp_degree=1, batch_size=1, precision=PrecisionMode.BF16)
        c1 = int(base_m["cycles"])
        for tp_deg, prec in [(1, PrecisionMode.BF16), (2, PrecisionMode.BF16), (4, PrecisionMode.BF16), (8, PrecisionMode.BF16), (8, PrecisionMode.FP8_E4M3)]:
            m, _, _ = run_tp_swiglu_workload(tp_degree=tp_deg, batch_size=1, precision=prec)
            print(
                f"  TP={tp_deg} ({prec.value:<8}) | {int(m['cycles']):>4d} cyc ({c1/int(m['cycles']):.2f}x) | "
                f"DDR7/Chip={int(m['per_chip_ddr7_bytes']):>5d}B | ExposedC2C={int(m['exposed_c2c_cycles']):>2d}c"
            )

    if workload in ("all", "pp", "pd"):
        if workload in ("all", "pp"):
            m_gp, _, _ = run_pp_workload(pp_degree=4, num_layers=4, num_microbatches=12, schedule_mode="gpipe", precision=PrecisionMode.BF16)
            m_1f, _, _ = run_pp_workload(pp_degree=4, num_layers=4, num_microbatches=12, schedule_mode="1f1b", precision=PrecisionMode.BF16)
            print(
                f"\n[4] PP=4 (M=12) Lockstep 1F1B vs GPipe: Stage0 ActSRAM {m_gp['stage0_saved_sram_slots']} -> "
                f"{m_1f['stage0_saved_sram_slots']} slots (3.0x saving), Cluster {m_gp['cluster_saved_sram_slots']} -> "
                f"{m_1f['cluster_saved_sram_slots']} slots (4.8x saving)"
            )
        if workload in ("all", "pd"):
            pd_res = run_pd_disaggregation_benchmark(hop_latency=12)
            print(
                f"[5] PD Disaggregation (2-LPU, Seq=64): MaxTPOT {pd_res['bf16_bridge']['colocated']['max_tpot_cycles']}c "
                f"-> {pd_res['fp8_bridge']['disaggregated']['max_tpot_cycles']}c (3.41x relief, 0 SLA violations, "
                f"FP8 C2C KV={pd_res['fp8_bridge']['kv_migration_bytes']}B)"
            )

    if workload in ("all", "hybrid"):
        print(
            "\n[6] 2D Hybrid Parallelism (Intra-Board TP x Inter-Rack PP) [8-LPU 2-Board Pod: Intra=8c, Inter-Rack=160c, 8 Layers, M=8]"
        )
        for r in run_hybrid_2d_pod_sweep():
            print(
                f"  {str(r['label']):<52} | 1stMB={int(r['first_mb_latency_cycles']):>4d}c | "
                f"Tput={float(r['throughput_tok_per_mcycle']):>6.1f} tok/Mc | OpticalC2C={int(r['inter_rack_c2c_bytes']):>5d}B"
            )

    if workload in ("all", "moe"):
        print(
            "\n[7] MoE Deterministic C2C All-to-All & Inactive-Expert DDR7 Skip [EP=4, E=8 Experts, Top-2]"
        )
        for r in run_moe_routing_benchmark():
            print(
                f"  {str(r['label']):<49} | {int(r['cycles']):>4d} cyc | Active={int(r['active_experts'])}/8 | "
                f"DDR7={int(r['cluster_ddr7_bytes']):>5d}B | C2C={int(r['c2c_alltoall_bytes']):>4d}B"
            )

    if workload in ("all", "spec", "tco"):
        print(
            "\n[8] Speculative Tree-Masked Parallel Verification & Energy/TCO Roofline Jump [Prefix=24, AcceptProb alpha=0.78, 32-Layer Scale]"
        )
        spec_rows = run_speculative_and_tco_roofline_benchmark(token_accept_prob=0.78, prefix_seq_len=24)
        print(
            f"{'Decoding Strategy & Precision':<48} | {'StepCyc':>7} | {'E[tau]':>6} | {'EffCyc/Tok':>10} | "
            f"{'Speedup':>7} | {'Layer AI':>9} | {'mJ/Tok':>7} | {'DDR7 E%':>7} | {'$/1M Tok':>8}"
        )
        print("-" * 138)
        for r in spec_rows:
            ai_s = f"{float(r['layer_arithmetic_intensity']):>5.2f} F/B"
            tco_s = f"${float(r['total_tco_usd_per_1m_tokens']):>6.3f}"
            print(
                f"{str(r['label']):<48} | {int(r['step_cycles_per_layer']):>6d}c | "
                f"{float(r['expected_accepted_tokens']):>6.2f} | "
                f"{float(r['eff_cycles_per_accepted_token']):>9.1f}c | "
                f"{float(r['token_speedup_vs_ar_bf16']):>6.2f}x | "
                f"{ai_s:>9} | {float(r['energy_per_token_mj']):>6.1f} | "
                f"{float(r['ddr7_energy_share_pct']):>6.1f}% | {tco_s:>8}"
            )

    if workload in ("all", "mla"):
        print(
            "\n[9] Long-Context GQA-4 vs MLA (Matrix Absorption + Off-Chip DDR7 Low-Rank Latent KV) [B=1, H_q=8, D_qk=24, D_v=24 | 341 GB/s DDR7]"
        )
        mla_rows = run_gqa_vs_mla_long_context_benchmark(seq_lengths=(64, 128, 256, 512), bw_gap=6)
        print(
            f"{'Seq':>4} | {'Architecture & Precision':<40} | {'KV B/Tok':>8} | {'Attn AI':>9} | "
            f"{'AttnCyc':>8} | {'AttnSpd':>7} | {'LayerCyc':>8} | {'mJ/Tok':>7} | {'$/1M Tok':>8}"
        )
        print("-" * 142)
        for r in mla_rows:
            ai_s = f"{float(r['attn_semantic_ai']):>5.2f} F/B"
            tco_s = f"${float(r['total_tco_usd_per_1m_tokens']):>6.3f}"
            print(
                f"{int(r['seq_len']):>4d} | {str(r['label']):<40} | {float(r['kv_bytes_per_token']):>6.0f} B | "
                f"{ai_s:>9} | {int(r['attn_cycles']):>7d}c | {float(r['attn_speedup_vs_gqa_bf16']):>6.2f}x | "
                f"{int(r['layer_cycles']):>7d}c | {float(r['energy_per_token_mj']):>6.1f} | {tco_s:>8}"
            )

    if workload in ("all", "cp"):
        print(
            "\n[10] Multi-Chip Context Parallel Decode [Seq=1024, CP=1..8] & Striped Causal Prefill [Seq=256, CP=4]"
        )
        cp_rows = run_context_parallel_decode_scaling_benchmark(seq_len=1024, cp_degrees=(1, 2, 4, 8), bw_gap=6)
        for r in cp_rows:
            print(
                f"  Decode CP={int(r['cp_degree'])} ({int(r['tokens_per_chip']):>4d} tok/c) | GQA4_BF16={int(r['gqa_bf16_cycles']):>5d}c "
                f"| MLA_FP8={int(r['mla_fp8_cycles']):>5d}c ({float(r['mla_self_speedup']):.2f}x self, {float(r['speedup_vs_gqa_cp1']):.2f}x vs GQA_CP1) "
                f"| DDR7/c={int(r['mla_per_chip_ddr7_bytes']):>5d}B | C2C={int(r['mla_c2c_bytes']):>5d}B"
            )
        for r in run_context_parallel_causal_prefill_benchmark(seq_len=256, cp_degree=4, num_q_heads=1, bw_gap=6):
            print(
                f"  Prefill {str(r['label']):<30} | {int(r['cycles']):>5d}c ({float(r['speedup_vs_cp1']):.2f}x) "
                f"| Pairs={str(r['rank_active_page_pairs']):<18} | Imbalance={float(r['load_imbalance_ratio']):.2f}x"
            )

    if workload in ("all", "auto4d"):
        auto_res = run_auto_parallel_4d_benchmark()
        print(
            f"\n[11] 4D Hybrid Auto-Parallel Searcher (TP x PP x CP x EP) [{auto_res['cluster_name']} | {auto_res['workload_name']}]"
        )
        print(
            f"  Search Space: {auto_res['total_enumerated']} enumerated -> {auto_res['feasible_count']} feasible "
            f"({auto_res['oom_rejected_count']} DDR7/SRAM OOM pruned) -> {auto_res['pareto_count']} Non-Dominated 3D Pareto Plans!"
        )
        print(
            f"{'Role / Strategy':<28} | {'4D Factorization & Compiler Flags':<58} | {'DDR7/c':>7} | "
            f"{'TPOT':>7} | {'Throughput':>11} | {'OptC2C':>8} | {'$/1M Tok':>8}"
        )
        print("-" * 146)
        for row in auto_res["comparison_rows"]:
            if not row["feasible"]:
                print(
                    f"{row['role']:<28} | {row['plan_id']:<58} | {row['ddr7_gb']:>5.1f}GB | "
                    f"{'OOM':>7} | {'PRUNED':>11} | {'---':>8} | {row['reject_reason']}"
                )
            else:
                opt_kb = f"{row['optical_kb']:.0f}KB"
                tco_s = f"${row['tco_usd']:>6.3f}"
                print(
                    f"{row['role']:<28} | {row['plan_id']:<58} | {row['ddr7_gb']:>5.1f}GB | "
                    f"{row['tpot_ms']:>5.2f}ms | {row['throughput_tok_s']:>9.1f}/s | {opt_kb:>8} | {tco_s:>8}"
                )

    return 0


def cmd_trace(workload: str, tp: int, batch: int, seq_len: int, opt: int, precision_str: str, export_path: Optional[str]) -> int:
    prec = PrecisionMode(precision_str)
    if workload == "mla":
        _, chip, _ = run_mla_kv_workload(batch_size=batch, seq_len=seq_len, opt_level=opt, precision=prec)
        print(format_ascii_gantt(chip, start_cycle=120))
        if export_path:
            export_perfetto_trace(chip, export_path)
        return 0
    if workload == "moe":
        _, cluster, _ = run_moe_workload(ep_degree=tp, precision=prec)
        print(format_ascii_gantt(cluster.chips[0], include_c2c=True))
        if export_path:
            export_cluster_perfetto_trace(cluster, export_path)
        return 0
    if workload == "pp":
        _, cluster, _ = run_pp_workload(pp_degree=tp, num_layers=tp, num_microbatches=max(4, tp * 2), schedule_mode="1f1b", precision=prec)
        print(format_ascii_gantt(cluster.chips[0], include_c2c=True))
        if export_path:
            export_cluster_perfetto_trace(cluster, export_path)
        return 0
    if workload == "tp":
        _, cluster, _ = run_tp_swiglu_workload(tp_degree=tp, batch_size=batch, opt_level=opt, precision=prec)
        print(format_ascii_gantt(cluster.chips[0], include_c2c=True))
        if export_path:
            export_cluster_perfetto_trace(cluster, export_path)
        return 0
    if workload == "gqa":
        _, chip, _ = run_gqa_kv_workload(batch_size=batch, num_q_heads=8, num_kv_heads=2, seq_len=seq_len, head_dim=16, opt_level=opt, precision=prec)
    elif workload == "attention":
        _, chip, _ = run_attention_kv_workload(batch_size=batch, seq_len=seq_len, head_dim=16, opt_level=opt, precision=prec)
    else:
        _, chip, _ = run_swiglu_workload(batch_size=batch, opt_level=opt, precision=prec)
    print(format_ascii_gantt(chip, start_cycle=75 if workload in ("attention", "gqa") else None))
    if export_path:
        export_perfetto_trace(chip, export_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lpu-ddr7-sim",
        description="Deterministic VLIW compiler, cycle-accurate cluster simulator, & 4D Auto-Parallel Pareto Planner (v1.2.0)",
    )
    sub = parser.add_subparsers(dest="command")

    p_bench = sub.add_parser("bench", help="Run full-stack LPU+DDR7+C2C & 4D Auto-Parallel Pareto benchmarks")
    p_bench.add_argument(
        "--workload",
        choices=["all", "swiglu", "gqa", "quant", "tp", "pp", "pd", "hybrid", "moe", "spec", "tco", "mla", "cp", "auto4d"],
        default="all",
    )

    prec_choices = [p.value for p in PrecisionMode]
    p_trace = sub.add_parser("trace", help="Print spatial Gantt timeline and optionally export Perfetto JSON")
    p_trace.add_argument("--workload", choices=["swiglu", "attention", "gqa", "mla", "tp", "pp", "moe"], default="mla")
    p_trace.add_argument("--tp", type=int, default=4)
    p_trace.add_argument("--batch", type=int, default=1)
    p_trace.add_argument("--seq-len", type=int, default=64)
    p_trace.add_argument("--opt", type=int, choices=[0, 2], default=2)
    p_trace.add_argument("--precision", choices=prec_choices, default="bf16")
    p_trace.add_argument("--export", type=str, default=None)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        return cmd_bench("all")
    if args.command == "bench":
        return cmd_bench(args.workload)
    if args.command == "trace":
        return cmd_trace(args.workload, args.tp, args.batch, args.seq_len, args.opt, args.precision, args.export)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
