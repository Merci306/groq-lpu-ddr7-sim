"""Cycle-Event-Driven Silicon Energy, Power, & Datacenter TCO Roofline Evaluator for LPU + Tier-2 DDR7."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class EnergyTechConfig:
    """
    4nm Spatial LPU + PAM3 GDDR7/DDR7 Tier-2 Memory Component Energy Model (at 1.0 GHz core clock):
    Notice the ~25x energy gap between Tier-1 On-Chip Flat SRAM (`0.45 pJ/B`) and Tier-2 Off-Chip DDR7 (`11.5 pJ/B`)!
    """

    clock_ghz: float = 1.0
    e_flop_bf16_pj: float = 0.35        # Systolic MXM BF16 FMA energy per FLOP (pJ)
    e_flop_fp8_pj: float = 0.22         # Systolic MXM FP8/INT8 energy per FLOP (pJ)
    e_vxm_op_pj: float = 6.0            # 8-lane VXM vector ALU / transcendental op (pJ)
    e_sxm_op_pj: float = 3.5            # 8-lane SXM transpose / online dequant op (pJ)
    e_sram_byte_pj: float = 0.45        # Tier-1 On-Chip Flat SRAM read/write per Byte (pJ)
    e_stream_hop_byte_pj: float = 0.12  # Arbiter-free 1D Stream Register shift per Byte per hop (pJ)
    e_ddr7_byte_pj: float = 11.5        # Tier-2 Off-Chip GDDR7/DDR7 DRAM array + PAM3 SerDes PHY per Byte (pJ)
    e_c2c_intra_byte_pj: float = 2.2    # Intra-board C2C SerDes per Byte (pJ)
    e_c2c_optical_byte_pj: float = 9.5  # Inter-rack optical C2C per Byte (pJ)
    static_leakage_watts: float = 48.0  # Static leakage + clock distribution idle power per card (Watts = nJ/cycle @ 1GHz)


@dataclass(frozen=True)
class TCOCostConfig:
    """Datacenter CapEx Amortization + OpEx Power TCO Parameters (32-Layer Production LLM Scale-Up)."""

    card_capex_usd: float = 18_500.0          # LPU + DDR7 accelerator card CapEx (USD)
    system_overhead_multiplier: float = 1.22  # Host CPU, C2C optical switch, chassis & networking multiplier
    amortization_years: float = 3.0           # 3-year straight-line hardware depreciation
    fleet_utilization: float = 0.75           # Average production cluster utilization
    datacenter_pue: float = 1.20              # Datacenter Power Usage Effectiveness
    electricity_usd_per_kwh: float = 0.085    # Industrial datacenter electricity rate ($/kWh)
    model_num_layers: int = 32                # Full LLM decoder layer count for end-to-end $/1M-token TCO
    scale_factor_to_70b_tile: float = 1024.0  # Spatial slice replication factor scaling compact 8x8 tile to full LPU die


class LPUDDR7EnergyTCORooflineEvaluator:
    """
    Evaluates Roofline Arithmetic Intensity, Silicon Energy Breakdown (DDR7 I/O vs On-Chip Compute/SRAM vs Static),
    Board Power (Watts), Tokens/s/Watt, and Datacenter TCO ($ / 1M Output Tokens) directly from cycle-accurate
    hardware simulation counters.
    """

    def __init__(
        self,
        energy_cfg: Optional[EnergyTechConfig] = None,
        tco_cfg: Optional[TCOCostConfig] = None,
        tile_width: int = 8,
    ):
        self.e_cfg = energy_cfg or EnergyTechConfig()
        self.t_cfg = tco_cfg or TCOCostConfig()
        self.vec_bytes = tile_width * 2  # 16 Bytes per 8-lane BF16 on-chip stream vector

    def evaluate_decoding_mode(
        self,
        layer_sim_metrics: Dict[str, object],
        expected_accepted_tokens: float,
        c2c_intra_bytes: int = 0,
        c2c_optical_bytes: int = 0,
    ) -> Dict[str, object]:
        """
        Given single-layer hardware verification metrics from `SpeculativeTreeDecodingCompiler.run_layer_verification`
        and expected accepted tokens per step `E[tau]` (`1.0` for standard autoregressive `B=1`), compute exact
        per-accepted-token latency, energy breakdown, Roofline efficiency, and $/1M-token TCO.
        """
        ec = self.e_cfg
        tc = self.t_cfg
        prec = str(layer_sim_metrics["precision"])
        is_low_prec = prec in ("fp8_e4m3", "int8")

        step_cycles = int(layer_sim_metrics["step_cycles"])
        total_flops = int(layer_sim_metrics["total_flops"])
        ddr7_bytes = int(layer_sim_metrics["total_ddr7_bytes"])
        sram_vec_ops = int(layer_sim_metrics["sram_vec_ops"])
        stream_vec_hops = int(layer_sim_metrics["stream_vec_hops"])
        vxm_ops = int(layer_sim_metrics["vxm_ops"])
        sxm_ops = int(layer_sim_metrics["sxm_ops"])

        # Scale per-slice simulated counters to full-width spatial LPU die (`scale_factor_to_70b_tile`)
        sf = tc.scale_factor_to_70b_tile
        e_flop = ec.e_flop_fp8_pj if is_low_prec else ec.e_flop_bf16_pj

        # Per-verification-step energy across `model_num_layers` layers (in picojoules -> millijoules: 1 mJ = 1e9 pJ)
        L = tc.model_num_layers
        compute_pj = L * sf * (total_flops * e_flop + vxm_ops * ec.e_vxm_op_pj + sxm_ops * ec.e_sxm_op_pj)
        onchip_sram_stream_pj = L * sf * (
            sram_vec_ops * self.vec_bytes * ec.e_sram_byte_pj
            + stream_vec_hops * self.vec_bytes * ec.e_stream_hop_byte_pj
        )
        ddr7_io_pj = L * sf * (ddr7_bytes * ec.e_ddr7_byte_pj)
        c2c_pj = L * sf * (c2c_intra_bytes * ec.e_c2c_intra_byte_pj + c2c_optical_bytes * ec.e_c2c_optical_byte_pj)

        step_time_sec = (L * step_cycles) / (ec.clock_ghz * 1e9)
        static_leakage_pj = (ec.static_leakage_watts * step_time_sec) * 1e12

        total_step_pj = compute_pj + onchip_sram_stream_pj + ddr7_io_pj + c2c_pj + static_leakage_pj
        total_step_mj = total_step_pj / 1e9

        # Normalize per ACCEPTED output token (`E[tau]`)!
        tau = max(1e-6, float(expected_accepted_tokens))
        eff_cycles_per_token_per_layer = step_cycles / tau
        token_time_sec = step_time_sec / tau
        tokens_per_sec = 1.0 / token_time_sec

        energy_per_token_mj = total_step_mj / tau
        ddr7_energy_pct = 100.0 * ddr7_io_pj / total_step_pj
        onchip_compute_sram_pct = 100.0 * (compute_pj + onchip_sram_stream_pj + c2c_pj) / total_step_pj
        static_leakage_pct = 100.0 * static_leakage_pj / total_step_pj

        avg_board_power_watts = (total_step_pj * 1e-12) / step_time_sec
        tokens_per_sec_per_watt = tokens_per_sec / avg_board_power_watts

        # Datacenter TCO ($ / 1M Output Tokens)
        effective_hours = tc.amortization_years * 365.0 * 24.0 * tc.fleet_utilization
        capex_usd_per_sec = (tc.card_capex_usd * tc.system_overhead_multiplier) / (effective_hours * 3600.0)
        capex_per_1m_tok_usd = 1e6 * token_time_sec * capex_usd_per_sec

        # 1 kWh = 3.6e6 Joules = 3.6e9 mJ
        kwh_per_1m_tok = (1e6 * energy_per_token_mj * tc.datacenter_pue) / 3.6e9
        opex_power_per_1m_tok_usd = kwh_per_1m_tok * tc.electricity_usd_per_kwh
        total_tco_per_1m_tok_usd = capex_per_1m_tok_usd + opex_power_per_1m_tok_usd

        return {
            "tree_name": layer_sim_metrics["tree_name"],
            "k_tree": int(layer_sim_metrics["k_tree"]),
            "precision": prec,
            "expected_accepted_tokens": tau,
            "step_cycles_per_layer": step_cycles,
            "eff_cycles_per_accepted_token": eff_cycles_per_token_per_layer,
            "ffn_arithmetic_intensity": float(layer_sim_metrics["ffn_arithmetic_intensity"]),
            "layer_arithmetic_intensity": float(layer_sim_metrics["layer_arithmetic_intensity"]),
            "ddr7_bytes_per_accepted_token_layer": ddr7_bytes / tau,
            "tokens_per_sec": tokens_per_sec,
            "avg_board_power_watts": avg_board_power_watts,
            "tokens_per_sec_per_watt": tokens_per_sec_per_watt,
            "energy_per_token_mj": energy_per_token_mj,
            "ddr7_energy_share_pct": ddr7_energy_pct,
            "onchip_compute_sram_share_pct": onchip_compute_sram_pct,
            "static_leakage_share_pct": static_leakage_pct,
            "capex_usd_per_1m_tokens": capex_per_1m_tok_usd,
            "opex_usd_per_1m_tokens": opex_power_per_1m_tok_usd,
            "total_tco_usd_per_1m_tokens": total_tco_per_1m_tok_usd,
        }
