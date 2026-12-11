"""
Side-by-side: original v1.2 link parameters vs. parameters taken from Groq ISCA'22
("A Software-defined Tensor Streaming Multiprocessor for Large-scale Machine Learning").

Paper numbers used (900 MHz TSP):
  - clock 900 MHz                                   (section 5.2)
  - intra-node C2C one-way latency, mean 217 cycles  (Table 2, 7 links x 100K samples) = 241 ns
  - global hop, pipelined, 722 ns                    (section 5.6, 256-TSP all-reduce = 3 hops)
  - link = 4 lanes x 25 Gbps = 12.5 GB/s; 320 B vector + 8 B header -> 12.2 GB/s effective (footnote 2)
  - per TSP: 7 local links (8-chip node fully connected) + 4 global links (section 2.2)

Cycle-level sections keep the original toy-sized workloads (tile_width = 8); only link latency changes.
"""

from __future__ import annotations

import dataclasses
import time

from lpu_ddr7.config import C2CConfig
from lpu_ddr7.quantization import PrecisionMode
from lpu_ddr7.profiler import trace as T
from lpu_ddr7.compiler.auto_parallel_4d import (
    AutoParallel4DPlanner,
    ClusterHardwareTopology,
    LLMWorkloadSpec,
)

ORIG_HOP = 12          # v1.2 default C2CConfig.hop_latency (1 GHz cycles = 12 ns)
REAL_HOP_NODE = 217    # Table 2 mean, 900 MHz cycles = 241 ns
REAL_HOP_GLOBAL = 650  # 722 ns at 900 MHz
LINK_GBS = 12.2        # effective per-link payload bandwidth


def hdr(title: str) -> None:
    print("\n" + "=" * 118)
    print(title)
    print("=" * 118)


def sec_tp() -> None:
    hdr("[3] TP strong scaling, SwiGLU K=32 N=64 D=64 (toy size)  |  hop 12 vs 217 cycles")
    for hop in (ORIG_HOP, REAL_HOP_NODE):
        cfg = C2CConfig(hop_latency=hop)
        base = None
        for tp in (1, 2, 4, 8):
            m, _, _ = T.run_tp_swiglu_workload(tp_degree=tp, batch_size=1, precision=PrecisionMode.BF16, c2c_cfg=cfg)
            c = int(m["cycles"])
            base = base or c
            print(f"  hop={hop:>3}  TP={tp}  {c:>5d} cyc  speedup {base / c:5.2f}x  exposedC2C={int(m['exposed_c2c_cycles']):>5d}c")


def sec_tp_vs_pp() -> None:
    hdr("[3b] TP=4 vs PP=4 frontier (4-layer SwiGLU, toy size)  |  hop 12 / 217 / 650 cycles")
    for r in T.run_tp_vs_pp_hop_latency_frontier(hop_latencies=(ORIG_HOP, REAL_HOP_NODE, REAL_HOP_GLOBAL)):
        print(
            f"  hop={int(r['hop_latency']):>3}  M=1 latency TP={int(r['tp_m1_latency_cycles']):>6d}c PP={int(r['pp_m1_latency_cycles']):>6d}c"
            f" -> {r['latency_winner']:<5} | M=8 tput TP={float(r['tp_throughput_tok_per_mcycle']):7.1f} PP={float(r['pp_throughput_tok_per_mcycle']):7.1f} tok/Mc"
            f" -> {r['throughput_winner']}"
        )


def sec_pd() -> None:
    hdr("[5] PD disaggregation (2 LPU, Seq=64)  |  hop 12 vs 217 cycles")
    for hop in (ORIG_HOP, REAL_HOP_NODE):
        r = T.run_pd_disaggregation_benchmark(hop_latency=hop)
        co = r["bf16_bridge"]["colocated"]
        de = r["fp8_bridge"]["disaggregated"]
        print(
            f"  hop={hop:>3}  colocated maxTPOT={co['max_tpot_cycles']:>5d}c (SLA viol {co['sla_violations']})  ->  "
            f"disagg FP8 maxTPOT={de['max_tpot_cycles']:>5d}c (SLA viol {de['sla_violations']})  "
            f"= {co['max_tpot_cycles'] / de['max_tpot_cycles']:.2f}x | TTFT {co['ttft_cycles']} -> {de['ttft_cycles']}c"
            f" | exposed KV mig {r['fp8_bridge']['exposed_kv_migration_cycles']}c"
        )


def sec_hybrid() -> None:
    hdr("[6] 2D hybrid TP x PP, 8 LPU / 2 boards (toy size)  |  (intra, inter) = (8, 160) vs (217, 650) cycles")
    for intra, inter in ((8, 160), (REAL_HOP_NODE, REAL_HOP_GLOBAL)):
        print(f"  -- intra={intra} inter={inter}")
        for r in T.run_hybrid_2d_pod_sweep(intra_hop_latency=intra, inter_hop_latency=inter):
            print(
                f"     {str(r['label']):<52} 1stMB={int(r['first_mb_latency_cycles']):>6d}c  "
                f"Tput={float(r['throughput_tok_per_mcycle']):6.1f} tok/Mc"
            )


def sec_moe() -> None:
    hdr("[7] MoE EP=4 all-to-all (toy size)  |  hop 12 vs 217 cycles")
    cases = [
        (0.0, "capacity_padded_static", PrecisionMode.BF16, "Balanced | Static Padded   | BF16"),
        (0.0, "exact_sparse_alltoall", PrecisionMode.BF16, "Balanced | Exact Sparse    | BF16"),
        (1.0, "capacity_padded_static", PrecisionMode.BF16, "HotSkew  | Static Padded   | BF16"),
        (1.0, "exact_sparse_alltoall", PrecisionMode.BF16, "HotSkew  | Sparse+DDR Skip | BF16"),
        (1.0, "exact_sparse_alltoall", PrecisionMode.FP8_E4M3, "HotSkew  | Sparse+DDR Skip | FP8"),
    ]
    for skew, mode, prec, label in cases:
        cyc = []
        for hop in (ORIG_HOP, REAL_HOP_NODE):
            m, _, _ = T.run_moe_workload(
                ep_degree=4, experts_per_rank=2, local_batch=3, d_dim=16, n_dim=32, top_k=2,
                skew_hot_expert_prob=skew, dispatch_mode=mode, precision=prec, hop_latency=hop,
            )
            cyc.append(int(m["cycles"]))
        print(f"  {label:<36} hop12={cyc[0]:>5d}c  hop217={cyc[1]:>5d}c  ({cyc[1] / cyc[0]:.2f}x slower)")


def sec_cp() -> None:
    hdr("[10] Context-parallel MLA decode Seq=1024 + striped prefill (toy size)  |  hop 12 vs 217 cycles")
    for hop in (ORIG_HOP, REAL_HOP_NODE):
        print(f"  -- hop={hop}")
        for r in T.run_context_parallel_decode_scaling_benchmark(seq_len=1024, cp_degrees=(1, 2, 4, 8), bw_gap=6, hop_latency=hop):
            print(
                f"     decode CP={int(r['cp_degree'])}  GQA4_BF16={int(r['gqa_bf16_cycles']):>6d}c  MLA_FP8={int(r['mla_fp8_cycles']):>6d}c"
                f"  MLA self-speedup {float(r['mla_self_speedup']):.2f}x"
            )
        for r in T.run_context_parallel_causal_prefill_benchmark(seq_len=256, cp_degree=4, num_q_heads=1, bw_gap=6, hop_latency=hop):
            print(f"     prefill {str(r['label']):<32} {int(r['cycles']):>6d}c ({float(r['speedup_vs_cp1']):.2f}x)")


# ----------------------------------------------------------------------------------------------------------
# 4D planner (real units: DeepSeek-MoE-320B, 64 cards)
# ----------------------------------------------------------------------------------------------------------
TOPO_ORIG = ClusterHardwareTopology()

TOPO_REAL_PARAMS = ClusterHardwareTopology(
    name="64-LPU 2-Rack Pod, Groq ISCA'22 link params",
    clock_ghz=0.9,
    hop_intra_board_cycles=REAL_HOP_NODE,     # 241 ns
    hop_intra_rack_cycles=REAL_HOP_GLOBAL,    # 722 ns
    hop_inter_rack_cycles=REAL_HOP_GLOBAL,    # 722 ns (paper's 256-TSP figure already spans racks)
    c2c_intra_board_bw_gbs=7 * LINK_GBS,      # 7 local links  = 85.4 GB/s per card
    c2c_intra_rack_bw_gbs=4 * LINK_GBS,       # 4 global links = 48.8 GB/s per card
    c2c_inter_rack_bw_gbs=2 * LINK_GBS,       # half of global ports leave the rack = 24.4 GB/s per card
    collective_hop_model="ring",
)

TOPO_REAL_MESH = dataclasses.replace(
    TOPO_REAL_PARAMS,
    name="64-LPU 2-Rack Pod, ISCA'22 params + full-mesh hop count",
    collective_hop_model="groq_mesh",
)

# Fixed plans re-evaluated under every profile: the v1.2 baselines + the v1.2 Pareto winners.
FIXED_PLANS = [
    ("Naive cross-board TP", dict(tp=32, pp=2, cp=1, ep=1, attn_arch="mla", precision="fp8_e4m3", rail_striped_pp=False, speculative_tree_k=1)),
    ("3D GQA-4 FP8", dict(tp=8, pp=2, cp=4, ep=8, attn_arch="gqa", precision="fp8_e4m3", rail_striped_pp=False, speculative_tree_k=1)),
    ("v1.2 min-latency", dict(tp=16, pp=1, cp=4, ep=32, attn_arch="mla", precision="fp8_e4m3", rail_striped_pp=False, speculative_tree_k=8)),
    ("v1.2 SLA pick", dict(tp=8, pp=2, cp=4, ep=32, attn_arch="mla", precision="fp8_e4m3", rail_striped_pp=True, speculative_tree_k=8)),
    ("v1.2 min-TCO", dict(tp=4, pp=4, cp=4, ep=16, attn_arch="mla", precision="fp8_e4m3", rail_striped_pp=True, speculative_tree_k=8)),
    ("TP=8 board-only", dict(tp=8, pp=8, cp=1, ep=8, attn_arch="mla", precision="fp8_e4m3", rail_striped_pp=True, speculative_tree_k=8)),
]


def fmt_plan(c) -> str:
    if not c.feasible:
        return f"{c.plan_id:<62} | {c.reject_reason}"
    return (
        f"{c.plan_id:<62} | TPOT {c.tpot_latency_ms:6.2f} ms | {c.cluster_throughput_tok_s:8.1f} tok/s | "
        f"${c.tco_usd_per_1m_tokens:6.3f}/1M | {c.avg_power_per_card_watts:5.0f} W/card"
    )


def sec_4d() -> None:
    wl = LLMWorkloadSpec()
    profiles = [
        ("A. v1.2 original (8/28/180 ns, 256/128/64 GB/s, ring hops)", TOPO_ORIG),
        ("B. ISCA'22 link params, ring hop count (params only)", TOPO_REAL_PARAMS),
        ("C. ISCA'22 link params + full-mesh hop count (Groq topology)", TOPO_REAL_MESH),
    ]
    hdr(f"[11] 4D auto-parallel planner | {wl.name} | 64 cards")
    for title, topo in profiles:
        planner = AutoParallel4DPlanner(topology=topo)
        res = planner.search_optimal_4d_plans(wl, tpot_sla_ms=2.0)
        print(f"\n  {title}")
        print(
            f"    calib: mxm_eff={planner.calib.mxm_systolic_efficiency} overlap={planner.calib.c2c_compute_overlap_ratio}"
            f" | {res['total_enumerated']} enumerated, {res['feasible_count']} feasible, {res['pareto_count']} on Pareto front"
        )
        print("    Pareto front (sorted by TPOT):")
        for c in res["pareto_frontier"]:
            print("      " + fmt_plan(c))
        print(f"    SLA(<=2 ms) pick : {fmt_plan(res['recommended_sla_plan'])}")
        print("    Fixed plans:")
        for name, kw in FIXED_PLANS:
            print(f"      {name:<22} " + fmt_plan(planner.evaluate_candidate(wl, **kw)))


if __name__ == "__main__":
    t0 = time.time()
    for fn in (sec_4d, sec_tp, sec_tp_vs_pp, sec_pd, sec_hybrid, sec_moe, sec_cp):
        t = time.time()
        try:
            fn()
        except Exception as e:  # keep going so one failing section does not hide the others
            print(f"  !! {fn.__name__} FAILED: {type(e).__name__}: {e}")
        print(f"  ({fn.__name__}: {time.time() - t:.1f}s)")
    print(f"\ntotal {time.time() - t0:.1f}s")
