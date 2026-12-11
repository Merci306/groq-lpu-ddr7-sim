"""
Energy / power / TCO: original v1.2 energy constants vs. constants traced to published sources.

| field                         | v1.2   | sourced | source                                                                  |
|-------------------------------|--------|---------|-------------------------------------------------------------------------|
| clock_ghz                     | 1.0    | 0.9     | Groq ISCA'22 s5.2; GroqCard datasheet "FP16 @900 MHz"                    |
| e_flop_bf16_pj  (per FLOP)    | 0.35   | 0.295   | TPUv4i ISCA'21 Table 2, 7 nm: bf16 mul 0.21 + fp32 add 0.38 = 0.59/MAC   |
| e_flop_fp8_pj   (per FLOP)    | 0.22   | 0.225   | same table: int8 mul 0.07 (FP8-mul proxy) + fp32 add 0.38 = 0.45/MAC     |
| e_sram_byte_pj                | 0.45   | 1.06    | same table: 32 KB SRAM 8.5 pJ / 64-bit (Groq MEM sub-bank ~64 KiB)       |
| e_ddr7_byte_pj                | 11.5   | 36.0    | 4.5 pJ/bit GDDR7: TPUv4i GDDR6 350-480 pJ/64b (I/O only) / Micron >50%   |
| e_c2c intra-board / rack /B   | 1.8/4.2| 64 / 64 | Microsoft Maia HC2026 scale-up fabric "<8pJ/b" (upper bound)             |
| e_c2c inter-rack optical /B   | 9.5    | 416     | FS 100G QSFP28 AOC "<2.2W each terminal" x2 / 100 Gb/s = 44 pJ/b + 8     |
| static_leakage_watts          | 48     | 70      | Groq ISCA'20 Fig.10: leak ~5% + clock ~20% of peak; x GroqCard TDP 275 W |
Unchanged (no primary source found): VXM/SXM op energy, stream-hop energy, TCO capex/PUE/$ per kWh.
"""

from __future__ import annotations

import contextlib
import dataclasses

import lpu_ddr7.profiler.energy_tco as ET
from lpu_ddr7.profiler import trace as T
from lpu_ddr7.compiler.auto_parallel_4d import AutoParallel4DPlanner, LLMWorkloadSpec

from realistic_bench import FIXED_PLANS, TOPO_ORIG, TOPO_REAL_MESH

_ORIG_CLS = ET.EnergyTechConfig
E_ORIG = _ORIG_CLS()
E_REAL = dataclasses.replace(
    E_ORIG,
    clock_ghz=0.9,
    e_flop_bf16_pj=0.295,
    e_flop_fp8_pj=0.225,
    e_sram_byte_pj=1.06,
    e_ddr7_byte_pj=36.0,
    e_c2c_intra_byte_pj=64.0,
    e_c2c_optical_byte_pj=416.0,
    static_leakage_watts=70.0,
)
C2C_REAL = dict(e_c2c_intra_board_pj=64.0, e_c2c_intra_rack_pj=64.0, e_c2c_inter_rack_pj=416.0)
TOPO_REAL_MESH_E = dataclasses.replace(TOPO_REAL_MESH, **C2C_REAL)


@contextlib.contextmanager
def energy_profile(cfg):
    """Make every default-constructed EnergyTechConfig inside energy_tco return `cfg`."""
    ET.EnergyTechConfig = lambda **kw: dataclasses.replace(cfg, **kw)
    try:
        yield
    finally:
        ET.EnergyTechConfig = _ORIG_CLS


def hdr(t: str) -> None:
    print("\n" + "=" * 128 + "\n" + t + "\n" + "=" * 128)


def sec_spec() -> None:
    hdr("[8] Speculative decode energy/TCO (32-layer scale)  |  v1.2 energy vs sourced energy")
    print(f"  {'mode':<46} | {'prof':<5} | {'mJ/tok':>7} | {'board W':>7} | {'DDR7%':>6} | {'core+SRAM%':>10} | {'static%':>7} | {'capex$':>7} | {'opex$':>7} | {'$/1M':>7}")
    for name, cfg in (("v1.2", E_ORIG), ("real", E_REAL)):
        with energy_profile(cfg):
            rows = T.run_speculative_and_tco_roofline_benchmark(token_accept_prob=0.78, prefix_seq_len=24)
        for r in rows:
            print(
                f"  {str(r['label']):<46} | {name:<5} | {float(r['energy_per_token_mj']):7.1f} | {float(r['avg_board_power_watts']):7.1f} | "
                f"{float(r['ddr7_energy_share_pct']):5.1f}% | {float(r['onchip_compute_sram_share_pct']):9.1f}% | {float(r['static_leakage_share_pct']):6.1f}% | "
                f"{float(r['capex_usd_per_1m_tokens']):7.3f} | {float(r['opex_usd_per_1m_tokens']):7.4f} | {float(r['total_tco_usd_per_1m_tokens']):7.3f}"
            )


def sec_mla() -> None:
    hdr("[9] GQA-4 vs MLA long-context energy (Seq=64 / 512)  |  v1.2 energy vs sourced energy")
    for name, cfg in (("v1.2", E_ORIG), ("real", E_REAL)):
        with energy_profile(cfg):
            rows = T.run_gqa_vs_mla_long_context_benchmark(seq_lengths=(64, 512), bw_gap=6)
        for r in rows:
            print(
                f"  {name:<5} Seq={int(r['seq_len']):>4} {str(r['label']):<40} | {float(r['energy_per_token_mj']):6.1f} mJ/tok | "
                f"${float(r['total_tco_usd_per_1m_tokens']):6.3f}/1M"
            )


def fmt(c) -> str:
    if not c.feasible:
        return f"{c.plan_id:<62} | {c.reject_reason}"
    return (
        f"{c.plan_id:<62} | TPOT {c.tpot_latency_ms:5.2f} ms | {c.cluster_throughput_tok_s:7.1f} tok/s | "
        f"{c.energy_per_token_mj:6.2f} mJ/tok | {c.avg_power_per_card_watts:5.1f} W/card | ${c.tco_usd_per_1m_tokens:6.3f}/1M"
    )


def sec_4d() -> None:
    wl = LLMWorkloadSpec()
    hdr(f"[11] 4D planner energy/TCO | {wl.name} | 64 cards")
    profiles = [
        ("A. v1.2 links + v1.2 energy", TOPO_ORIG, E_ORIG),
        ("C. ISCA'22 links (full-mesh) + v1.2 energy", TOPO_REAL_MESH, dataclasses.replace(E_ORIG, clock_ghz=0.9)),
        ("D. ISCA'22 links (full-mesh) + sourced energy", TOPO_REAL_MESH_E, E_REAL),
    ]
    for title, topo, ecfg in profiles:
        planner = AutoParallel4DPlanner(topology=topo, energy_cfg=ecfg)
        res = planner.search_optimal_4d_plans(wl, tpot_sla_ms=2.0)
        print(f"\n  {title}   ({res['feasible_count']} feasible, {res['pareto_count']} Pareto)")
        for c in res["pareto_frontier"]:
            print("    Pareto  " + fmt(c))
        print("    SLA     " + fmt(res["recommended_sla_plan"]))
        for name, kw in FIXED_PLANS:
            print(f"    {name:<22} " + fmt(planner.evaluate_candidate(wl, **kw)))

    # One-at-a-time: start from profile C, switch ONE parameter group to the sourced value.
    hdr("[11b] One-at-a-time sensitivity on the SLA plan TP=8 x PP=2 x CP=4 x EP=32, MLA FP8, Tree8+RailStripe (from profile C)")
    sla_kw = dict(tp=8, pp=2, cp=4, ep=32, attn_arch="mla", precision="fp8_e4m3", rail_striped_pp=True, speculative_tree_k=8)
    base_e = dataclasses.replace(E_ORIG, clock_ghz=0.9)
    steps = [
        ("baseline (profile C)", TOPO_REAL_MESH, base_e),
        ("MAC energy 0.35/0.22 -> 0.295/0.225", TOPO_REAL_MESH, dataclasses.replace(base_e, e_flop_bf16_pj=0.295, e_flop_fp8_pj=0.225)),
        ("SRAM 0.45 -> 1.06 pJ/B", TOPO_REAL_MESH, dataclasses.replace(base_e, e_sram_byte_pj=1.06)),
        ("GDDR7 11.5 -> 36 pJ/B", TOPO_REAL_MESH, dataclasses.replace(base_e, e_ddr7_byte_pj=36.0)),
        ("C2C 1.8/4.2/9.5 -> 64/64/416 pJ/B", TOPO_REAL_MESH_E, base_e),
        ("static 48 -> 70 W", TOPO_REAL_MESH, dataclasses.replace(base_e, static_leakage_watts=70.0)),
        ("all sourced (profile D)", TOPO_REAL_MESH_E, E_REAL),
    ]
    wl = LLMWorkloadSpec()
    base = None
    for label, topo, ecfg in steps:
        c = AutoParallel4DPlanner(topology=topo, energy_cfg=ecfg).evaluate_candidate(wl, **sla_kw)
        base = base or c
        print(
            f"  {label:<38} | {c.energy_per_token_mj:6.2f} mJ/tok ({c.energy_per_token_mj / base.energy_per_token_mj:5.2f}x) | "
            f"{c.avg_power_per_card_watts:5.1f} W/card | ${c.tco_usd_per_1m_tokens:6.3f}/1M"
        )


if __name__ == "__main__":
    for fn in (sec_4d, sec_spec, sec_mla):
        try:
            fn()
        except Exception as e:
            print(f"  !! {fn.__name__} FAILED: {type(e).__name__}: {e}")
