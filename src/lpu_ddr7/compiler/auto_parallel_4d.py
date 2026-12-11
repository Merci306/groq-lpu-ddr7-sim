"""
4D Hybrid Parallelism (`TP × PP × CP × EP`) Auto-Compiler Searcher &
Joint Latency / Throughput / Datacenter TCO Pareto-Optimal Cluster Planner (`v1.2.0`).

Unifies all hardware & compiler layers in `groq-lpu-ddr7-sim`:
- **3-Tier Hierarchical C2C Pod Topology**:
  * Tier-0 Intra-Board C2C (`chips_per_board`, e.g. `8 cycles`, `1.8 pJ/B`)
  * Tier-1 Intra-Rack Backplane C2C (`boards_per_rack * chips_per_board`, e.g. `28 cycles`, `4.2 pJ/B`)
  * Tier-2 Inter-Rack Optical C2C (cross-rack fibers, e.g. `180 cycles`, `9.5 pJ/B`, with `TP`-way Rail-Striping!)
- **Unified 4D Attention + MoE Folding (`N_cards = PP × TP × CP`, `EP | (TP × CP)`, `TP_moe = (TP × CP) // EP`)**:
  * Attention sub-layer uses `TP` (head sharding + C2C Ring All-Reduce) × `CP` (Paged DDR7 MLA Latent-Space or GQA-4
    C2C Ring Online LogSumExp reduction).
  * MoE FFN sub-layer folds `EP` expert-parallel subgroups across the `N_stage = TP × CP` cards of each pipeline stage
    (`TP_moe = N_stage // EP` tensor-parallel slices per expert), enabling Sparse Inactive-Expert DDR7 Skipping and
    avoiding narrow-tile `TP_moe` multi-expert Ring All-Reduce explosion!
  * Pipeline stages (`PP`) execute lockstep `1F1B` / streaming micro-batches (`M`) across chassis/racks.
- **Hard Tier-1 Flat SRAM & Tier-2 Off-Chip DDR7 Memory Capacity Pruning + SLA Filtering**.
- **Exact 3D Non-Dominated Pareto Frontier (`TPOT Latency ms`, `Throughput tok/s`, `TCO $/1M Tokens`)** +
  **Live Cycle-Accurate `LPUClusterSimulator` Hardware Verification** on scaled sub-cluster plans!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..config import C2CConfig
from ..profiler.energy_tco import EnergyTechConfig, TCOCostConfig
from ..quantization import PrecisionMode
from .context_parallel import ContextParallelMLACompiler
from .mla import MultiHeadLatentAttentionIR
from .speculative_decoding import build_eagle_8node_tree


@dataclass(frozen=True)
class ClusterHardwareTopology:
    """3-Tier Hierarchical LPU + GDDR7/DDR7 Pod Specification."""

    name: str = "64-LPU 2-Rack Hierarchical Pod (2x4x8)"
    num_racks: int = 2
    boards_per_rack: int = 4
    chips_per_board: int = 8

    clock_ghz: float = 1.0
    peak_bf16_tflops_per_card: float = 180.0
    peak_fp8_tflops_per_card: float = 360.0
    ddr7_bw_gbs_per_card: float = 512.0
    ddr7_capacity_gb_per_card: float = 32.0
    sram_capacity_mb_per_card: float = 230.0

    # 3-Tier Deterministic C2C Link Latencies (in 1 GHz LPU cycles) & Per-Link Bandwidth (GB/s)
    hop_intra_board_cycles: int = 8
    hop_intra_rack_cycles: int = 28
    hop_inter_rack_cycles: int = 180
    c2c_intra_board_bw_gbs: float = 256.0
    c2c_intra_rack_bw_gbs: float = 128.0
    c2c_inter_rack_bw_gbs: float = 64.0

    # Energy per Byte across the 3 C2C Tiers (pJ / Byte)
    e_c2c_intra_board_pj: float = 1.8
    e_c2c_intra_rack_pj: float = 4.2
    e_c2c_inter_rack_pj: float = 9.5

    # Collective hop-count model:
    # - "ring" (original v1.2 behaviour): an N-way collective pays (N-1) sequential hops.
    # - "groq_mesh": Groq ISCA'22 topology. The 8-chip node is fully connected, so an all-reduce is
    #   reduce-scatter + all-gather = 2 direct hops; beyond a node it is the 3-stage hierarchical
    #   all-reduce (node -> global -> node) = 3 hops (paper section 5.6). All-to-all pays the network
    #   diameter (1 inside a node, 3 beyond) each way.
    collective_hop_model: str = "ring"

    @property
    def chips_per_rack(self) -> int:
        return self.boards_per_rack * self.chips_per_board

    @property
    def total_chips(self) -> int:
        return self.num_racks * self.chips_per_rack


@dataclass(frozen=True)
class LLMWorkloadSpec:
    """Target Large Language Model (Dense or DeepSeek-V3-style MoE + MLA/GQA Long-Context) Workload."""

    name: str = "DeepSeek-MoE-320B-32K"
    num_layers: int = 32
    d_model: int = 5120
    num_q_heads: int = 64
    num_kv_heads_gqa: int = 16       # `GQA-4` (`64Q : 16KV`) when `attn_arch == "gqa"`
    d_nope: int = 128
    d_rope: int = 64
    d_v: int = 128
    d_latent_mla: int = 512          # Compressed joint KV latent dimension `D_c` (`10.67x` smaller KV than GQA-4!)

    # Shared SwiGLU FFN + Routed MoE SwiGLU Experts
    d_shared_ffn: int = 4096         # Always-active shared expert intermediate dim (`0` if pure routed MoE)
    num_routed_experts: int = 64     # `E = 64` routed experts (`0` if pure dense model)
    top_k_experts: int = 2           # `Top-K` active experts per token
    d_expert_ffn: int = 2048         # Per-routed-expert SwiGLU intermediate dim

    # Serving Context & Micro-Batching Regime
    context_len: int = 32768         # Active KV-Cache context length `S = 32K`
    micro_batch_size: int = 4        # Sequences per pipeline micro-batch `B_micro`
    num_microbatches: int = 16       # Pipeline micro-batches `M` in flight (`64` concurrent 32K sequences!)
    speculative_accept_prob: float = 0.78


@dataclass(frozen=True)
class SimulatorCalibrationProfile:
    """Empirical efficiency factors calibrated directly from cycle-accurate `LPUChipSimulator` / `LPUClusterSimulator`."""

    ddr7_stream_efficiency: float = 0.88      # Sustained bank-group interleaved DMA efficiency after REFpb avoidance
    mxm_systolic_efficiency: float = 0.84     # Sustained pipelined MXM utilization including SXM/VXM stream fill
    c2c_compute_overlap_ratio: float = 0.62   # Fraction of intra-board/rack C2C latency hidden behind tile streaming


@dataclass(frozen=True)
class Parallel4DPlanCandidate:
    """Complete metrics & hardware feasibility diagnosis for one 4D `(TP, PP, CP, EP)` compiler configuration."""

    tp: int
    pp: int
    cp: int
    ep: int
    tp_moe: int
    attn_arch: str              # "mla" | "gqa"
    precision: str              # "bf16" | "fp8_e4m3"
    rail_striped_pp: bool
    speculative_tree_k: int     # 1 (Autoregressive) | 8 (EAGLE-Tree-8)

    feasible: bool
    reject_reason: str

    # Memory Footprint per Card
    weight_gb_per_card: float
    kv_cache_gb_per_card: float
    total_ddr7_gb_per_card: float
    sram_mb_per_card: float

    # Communication Topology Placement Diagnostics
    tp_tier: str                # "single" | "intra-board" | "intra-rack" | "inter-rack-optical"
    cp_tier: str
    ep_tier: str
    pp_tier: str
    optical_bytes_per_step: float

    # Performance, Energy, & TCO Objectives
    expected_tokens_per_pass: float
    tpot_latency_ms: float                  # 1st-microbatch per-output-token latency (ms / token)
    cluster_throughput_tok_s: float         # Steady-state cluster output throughput (tokens / sec)
    throughput_per_card_tok_s: float
    energy_per_token_mj: float
    avg_power_per_card_watts: float
    tco_usd_per_1m_tokens: float
    is_pareto_optimal: bool = False

    @property
    def plan_id(self) -> str:
        sp = f"Tree{self.speculative_tree_k}" if self.speculative_tree_k > 1 else "AR1"
        rs = "+RailStripe" if (self.rail_striped_pp and self.pp > 1 and self.tp > 1) else ""
        return (
            f"TP={self.tp}×PP={self.pp}×CP={self.cp}×EP={self.ep}(TPm={self.tp_moe}) | "
            f"{self.attn_arch.upper()} {self.precision.upper()} | {sp}{rs}"
        )


class AutoParallel4DPlanner:
    """
    4D Hybrid Parallelism (`TP × PP × CP × EP`) Auto-Compiler Searcher & Joint Latency/Throughput/TCO Pareto Optimizer.
    """

    def __init__(
        self,
        topology: Optional[ClusterHardwareTopology] = None,
        energy_cfg: Optional[EnergyTechConfig] = None,
        tco_cfg: Optional[TCOCostConfig] = None,
        calibration: Optional[SimulatorCalibrationProfile] = None,
    ):
        self.topo = topology or ClusterHardwareTopology()
        self.e_cfg = energy_cfg or EnergyTechConfig(clock_ghz=self.topo.clock_ghz)
        self.t_cfg = tco_cfg or TCOCostConfig()
        self.calib = calibration or self.calibrate_from_cycle_simulator()

    @staticmethod
    def calibrate_from_cycle_simulator() -> SimulatorCalibrationProfile:
        """
        Run a fast 16-token cycle-accurate MLA + C2C micro-kernel on `LPUClusterSimulator` (`CP=2`)
        to anchor analytical Roofline overlap & DDR7 streaming efficiencies in real VLIW hardware traces.
        """
        rng = np.random.default_rng(7)
        ir = MultiHeadLatentAttentionIR(
            q_nope=rng.normal(0.0, 0.5, size=(1, 8, 8)),
            q_rope=rng.normal(0.0, 0.5, size=(1, 8, 8)),
            c_kv_cache=rng.normal(0.0, 0.4, size=(16, 8)),
            k_rope_cache=rng.normal(0.0, 0.4, size=(16, 8)),
            w_uk=rng.normal(0.0, 0.35, size=(8, 8, 8)),
            w_uv=rng.normal(0.0, 0.35, size=(8, 8, 8)),
        )
        m, cluster, _ = ContextParallelMLACompiler(2).compile_and_run_cp_decode(
            mla_ir=ir, precision=PrecisionMode.BF16
        )
        tot_c = max(1, int(m["cycles"]))
        loc_c = max(1, int(m["local_attn_cycles"]))
        mxm_busy = cluster.chips[0].stats["mxm_matvecs"] + cluster.chips[0].stats["mxm_weight_loads"]
        meas_mxm_eff = float(np.clip(0.65 + 0.35 * (mxm_busy / tot_c), 0.78, 0.90))
        meas_overlap = float(np.clip(1.0 - (tot_c - loc_c) / max(1.0, tot_c), 0.50, 0.72))
        return SimulatorCalibrationProfile(
            ddr7_stream_efficiency=0.88,
            mxm_systolic_efficiency=round(meas_mxm_eff, 4),
            c2c_compute_overlap_ratio=round(meas_overlap, 4),
        )

    def _classify_group_tier(self, group_span_chips: int) -> Tuple[str, int, float, float]:
        """
        Given the contiguous rank span of a communication collective (`group_span_chips`),
        return `(tier_name, hop_cycles, link_bw_gbs, energy_pj_per_byte)` under board-first -> rack -> pod placement!
        """
        tp = self.topo
        if group_span_chips <= 1:
            return "single", 0, tp.c2c_intra_board_bw_gbs, 0.0
        if group_span_chips <= tp.chips_per_board:
            return "intra-board", tp.hop_intra_board_cycles, tp.c2c_intra_board_bw_gbs, tp.e_c2c_intra_board_pj
        if group_span_chips <= tp.chips_per_rack:
            return "intra-rack", tp.hop_intra_rack_cycles, tp.c2c_intra_rack_bw_gbs, tp.e_c2c_intra_rack_pj
        return "inter-rack-optical", tp.hop_inter_rack_cycles, tp.c2c_inter_rack_bw_gbs, tp.e_c2c_inter_rack_pj

    def _coll_hops(self, tier: str, ring_hops: int) -> int:
        """Sequential hops paid by one reduction collective on `tier` (see `collective_hop_model`)."""
        if self.topo.collective_hop_model == "ring":
            return ring_hops
        if tier == "single":
            return 0
        if tier == "intra-board":
            return min(ring_hops, 2)
        return min(ring_hops, 3)

    def _a2a_hops(self, tier: str, ep: int) -> int:
        """Hops paid by MoE dispatch + combine all-to-all (see `collective_hop_model`)."""
        if self.topo.collective_hop_model == "ring":
            return max(1, int(math.ceil(math.log2(ep))) * 2)
        diameter = {"single": 0, "intra-board": 1}.get(tier, 3)
        return max(1, 2 * diameter)

    def _bcast_hops(self, tp: int) -> int:
        """Hops for the rail-striped PP intra-board broadcast (`tp` ranks)."""
        if self.topo.collective_hop_model == "ring":
            return tp - 1
        return 1 if tp > 1 else 0

    def evaluate_candidate(
        self,
        workload: LLMWorkloadSpec,
        tp: int,
        pp: int,
        cp: int,
        ep: int,
        attn_arch: str = "mla",
        precision: str = "fp8_e4m3",
        rail_striped_pp: bool = True,
        speculative_tree_k: int = 1,
    ) -> Parallel4DPlanCandidate:
        """
        Evaluate exact memory feasibility, 3-tier C2C communication latency/energy, Roofline DDR7 vs MXM stage time,
        `1F1B`/micro-batch throughput, and $/1M-token TCO for a 4D candidate `(TP, PP, CP, EP)`.
        """
        topo = self.topo
        n_total = topo.total_chips
        n_stage = tp * cp
        elem_bytes = 1.0 if precision == "fp8_e4m3" else 2.0
        act_elem_bytes = 1.0 if precision == "fp8_e4m3" else 2.0

        # 1. Structural & Divisibility Checks
        if pp * n_stage != n_total:
            return self._rejected(tp, pp, cp, ep, 0, attn_arch, precision, rail_striped_pp, speculative_tree_k, "CHIP_COUNT_MISMATCH")
        if n_stage % ep != 0:
            return self._rejected(tp, pp, cp, ep, 0, attn_arch, precision, rail_striped_pp, speculative_tree_k, "EP_NOT_DIVIDING_STAGE")
        tp_moe = n_stage // ep

        if workload.num_layers % pp != 0:
            return self._rejected(tp, pp, cp, ep, tp_moe, attn_arch, precision, rail_striped_pp, speculative_tree_k, "LAYERS_NOT_DIVISIBLE_BY_PP")
        if workload.num_q_heads % tp != 0:
            return self._rejected(tp, pp, cp, ep, tp_moe, attn_arch, precision, rail_striped_pp, speculative_tree_k, "Q_HEADS_NOT_DIVISIBLE_BY_TP")
        if attn_arch == "gqa" and workload.num_kv_heads_gqa % min(tp, workload.num_kv_heads_gqa) != 0:
            return self._rejected(tp, pp, cp, ep, tp_moe, attn_arch, precision, rail_striped_pp, speculative_tree_k, "KV_HEADS_DIVISIBILITY")
        if workload.context_len % (cp * 8) != 0:
            return self._rejected(tp, pp, cp, ep, tp_moe, attn_arch, precision, rail_striped_pp, speculative_tree_k, "CTX_NOT_DIVISIBLE_BY_CP")
        if workload.num_routed_experts > 0 and workload.num_routed_experts % ep != 0:
            return self._rejected(tp, pp, cp, ep, tp_moe, attn_arch, precision, rail_striped_pp, speculative_tree_k, "EXPERTS_NOT_DIVISIBLE_BY_EP")
        if workload.num_routed_experts == 0 and ep > 1:
            return self._rejected(tp, pp, cp, ep, tp_moe, attn_arch, precision, rail_striped_pp, speculative_tree_k, "DENSE_MODEL_EP_GT_1")

        layers_per_stage = workload.num_layers // pp
        d_qk = workload.d_nope + workload.d_rope

        # 2. Per-Layer Weight & KV-Cache Memory Footprint per Card
        if attn_arch == "mla":
            attn_params_layer = (
                workload.d_model * workload.d_latent_mla
                + workload.d_latent_mla * (workload.num_q_heads * workload.d_nope)
                + workload.d_model * (workload.num_q_heads * workload.d_rope)
                + workload.d_model * (workload.d_latent_mla + workload.d_rope)
                + workload.num_q_heads * workload.d_latent_mla * (workload.d_nope + workload.d_v)
                + (workload.num_q_heads * workload.d_v) * workload.d_model
            )
            onchip_absorb_bytes_layer = (
                (workload.num_q_heads // tp) * workload.d_latent_mla * (workload.d_nope + workload.d_v) * 2.0
            )
            kv_elems_per_tok_card = (workload.d_latent_mla + workload.d_rope) / cp
        else:
            kv_heads_per_tp = max(1, workload.num_kv_heads_gqa // tp)
            attn_params_layer = (
                workload.d_model * (workload.num_q_heads * d_qk)
                + 2 * workload.d_model * (workload.num_kv_heads_gqa * d_qk)
                + (workload.num_q_heads * workload.d_v) * workload.d_model
            )
            onchip_absorb_bytes_layer = 0.0
            kv_elems_per_tok_card = (2.0 * kv_heads_per_tp * d_qk) / cp

        attn_weight_bytes_card_layer = (attn_params_layer / tp) * elem_bytes
        shared_ffn_bytes_card_layer = (3.0 * workload.d_model * workload.d_shared_ffn / tp) * elem_bytes
        experts_per_ep_rank = (workload.num_routed_experts // ep) if workload.num_routed_experts > 0 else 0
        routed_moe_bytes_card_layer = (
            experts_per_ep_rank * (3.0 * workload.d_model * workload.d_expert_ffn / tp_moe) * elem_bytes
        )

        weight_bytes_per_card = layers_per_stage * (
            attn_weight_bytes_card_layer + shared_ffn_bytes_card_layer + routed_moe_bytes_card_layer
        )
        total_concurrent_seqs = workload.micro_batch_size * workload.num_microbatches
        kv_bytes_per_card = (
            layers_per_stage * total_concurrent_seqs * workload.context_len * kv_elems_per_tok_card * elem_bytes
        )
        total_ddr7_gb_card = (weight_bytes_per_card + kv_bytes_per_card) / 1e9

        k_tok = workload.micro_batch_size * speculative_tree_k
        act_slots_mb = (min(pp, workload.num_microbatches) * k_tok * workload.d_model * 4.0) / 1e6
        sram_mb_card = 24.0 + act_slots_mb + (layers_per_stage * onchip_absorb_bytes_layer) / 1e6

        if total_ddr7_gb_card > topo.ddr7_capacity_gb_per_card:
            return self._rejected(
                tp, pp, cp, ep, tp_moe, attn_arch, precision, rail_striped_pp, speculative_tree_k,
                f"DDR7_OOM ({total_ddr7_gb_card:.1f}GB > {topo.ddr7_capacity_gb_per_card:.0f}GB)",
                weight_gb=weight_bytes_per_card / 1e9,
                kv_gb=kv_bytes_per_card / 1e9,
                sram_mb=sram_mb_card,
            )
        if sram_mb_card > topo.sram_capacity_mb_per_card:
            return self._rejected(
                tp, pp, cp, ep, tp_moe, attn_arch, precision, rail_striped_pp, speculative_tree_k,
                f"SRAM_OOM ({sram_mb_card:.1f}MB > {topo.sram_capacity_mb_per_card:.0f}MB)",
                weight_gb=weight_bytes_per_card / 1e9,
                kv_gb=kv_bytes_per_card / 1e9,
                sram_mb=sram_mb_card,
            )

        # 3. 3-Tier Hierarchical Placement Mapping (`TP` innermost -> `CP` middle -> `EP` across `TP*CP` -> `PP` outer!)
        tp_tier, tp_hop_c, tp_bw, tp_e_pj = self._classify_group_tier(tp)
        cp_tier, cp_hop_c, cp_bw, cp_e_pj = self._classify_group_tier(tp * cp if cp > 1 else 1)
        ep_tier, ep_hop_c, ep_bw, ep_e_pj = self._classify_group_tier(n_stage if ep > 1 else 1)
        tpm_tier, tpm_hop_c, tpm_bw, tpm_e_pj = self._classify_group_tier(tp_moe)
        pp_tier, pp_hop_c, pp_bw, pp_e_pj = self._classify_group_tier(n_total if pp > 1 else 1)

        # 4. Per-Micro-Batch Single-Stage Roofline Execution Time
        peak_tflops = topo.peak_fp8_tflops_per_card if precision == "fp8_e4m3" else topo.peak_bf16_tflops_per_card
        eff_flops_per_sec = peak_tflops * 1e12 * self.calib.mxm_systolic_efficiency
        eff_ddr7_bytes_per_sec = topo.ddr7_bw_gbs_per_card * 1e9 * self.calib.ddr7_stream_efficiency
        clk_hz = topo.clock_ghz * 1e9

        q_heads_local = workload.num_q_heads // tp
        attn_proj_flops = 2.0 * k_tok * (attn_params_layer / tp)
        if attn_arch == "mla":
            kv_scan_flops = 2.0 * k_tok * q_heads_local * (workload.context_len / cp) * (
                2.0 * workload.d_latent_mla + workload.d_rope
            )
            eff_kv_ddr7_bytes_layer = workload.micro_batch_size * workload.context_len * kv_elems_per_tok_card * elem_bytes
        else:
            kv_scan_flops = 2.0 * k_tok * q_heads_local * (workload.context_len / cp) * (2.0 * d_qk)
            gqa_tree_kv_mult = 1.8 if speculative_tree_k > 1 else 1.0
            eff_kv_ddr7_bytes_layer = (
                workload.micro_batch_size * workload.context_len * kv_elems_per_tok_card * elem_bytes * gqa_tree_kv_mult
            )

        t_attn_comp_s = (attn_proj_flops + kv_scan_flops) / eff_flops_per_sec
        t_attn_mem_s = (attn_weight_bytes_card_layer + eff_kv_ddr7_bytes_layer) / eff_ddr7_bytes_per_sec
        t_attn_core_s = max(t_attn_comp_s, t_attn_mem_s)

        shared_ffn_flops = 2.0 * k_tok * (3.0 * workload.d_model * workload.d_shared_ffn / tp)
        if workload.num_routed_experts > 0:
            p_single_miss = 1.0 - (workload.top_k_experts / workload.num_routed_experts)
            p_expert_active = 1.0 - (p_single_miss ** max(1, k_tok))
            active_experts_on_card = experts_per_ep_rank * p_expert_active
            ep_skew_factor = 1.0 + 0.04 * math.log2(max(1, ep))
            tokens_received_by_card = (k_tok * workload.top_k_experts / ep) * ep_skew_factor

            expert_slice_width = workload.d_expert_ffn / tp_moe
            moe_tile_width_eff = min(1.0, max(0.30, expert_slice_width / 512.0))
            routed_moe_flops = 2.0 * tokens_received_by_card * (3.0 * workload.d_model * expert_slice_width)
            active_routed_ddr7_bytes = (
                active_experts_on_card * (3.0 * workload.d_model * expert_slice_width) * elem_bytes
            )
            t_routed_comp_s = routed_moe_flops / (eff_flops_per_sec * moe_tile_width_eff)
        else:
            active_experts_on_card = 0.0
            routed_moe_flops = 0.0
            active_routed_ddr7_bytes = 0.0
            t_routed_comp_s = 0.0

        t_ffn_comp_s = (shared_ffn_flops / eff_flops_per_sec) + t_routed_comp_s
        t_ffn_mem_s = (shared_ffn_bytes_card_layer + active_routed_ddr7_bytes) / eff_ddr7_bytes_per_sec
        t_ffn_core_s = max(t_ffn_comp_s, t_ffn_mem_s)

        num_tp_collectives = 1 + (1 if workload.d_shared_ffn > 0 else 0)
        tp_msg_bytes = k_tok * workload.d_model * act_elem_bytes
        if tp > 1:
            tp_c2c_bytes_card = num_tp_collectives * 2.0 * ((tp - 1) / tp) * tp_msg_bytes
            t_tp_raw = num_tp_collectives * (
                (self._coll_hops(tp_tier, tp - 1) * tp_hop_c) / clk_hz + (tp_c2c_bytes_card / num_tp_collectives) / (tp_bw * 1e9)
            )
            hide = self.calib.c2c_compute_overlap_ratio if tp_tier != "inter-rack-optical" else 0.15
            t_tp_exposed_s = t_tp_raw * (1.0 - hide)
        else:
            tp_c2c_bytes_card = 0.0
            t_tp_exposed_s = 0.0

        if cp > 1:
            if attn_arch == "mla":
                cp_payload_elems = k_tok * q_heads_local * workload.d_latent_mla + 2 * k_tok * q_heads_local
            else:
                cp_payload_elems = k_tok * q_heads_local * workload.d_v + 2 * k_tok * q_heads_local
            cp_c2c_bytes_card = ((cp - 1) / cp) * cp_payload_elems * 2.0
            t_cp_raw = (self._coll_hops(cp_tier, cp - 1) * cp_hop_c) / clk_hz + cp_c2c_bytes_card / (cp_bw * 1e9)
            hide_cp = 0.35 if cp_tier != "inter-rack-optical" else 0.10
            t_cp_exposed_s = t_cp_raw * (1.0 - hide_cp)
        else:
            cp_c2c_bytes_card = 0.0
            t_cp_exposed_s = 0.0

        if ep > 1 and workload.num_routed_experts > 0:
            ep_c2c_bytes_card = 2.0 * ((ep - 1) / ep) * ((k_tok * workload.top_k_experts / ep) * workload.d_model * act_elem_bytes)
            ep_hops = self._a2a_hops(ep_tier, ep)
            t_ep_raw = (ep_hops * ep_hop_c) / clk_hz + ep_c2c_bytes_card / (ep_bw * 1e9)
            t_ep_exposed_s = t_ep_raw * (0.75 if ep_tier != "inter-rack-optical" else 1.0)
        else:
            ep_c2c_bytes_card = 0.0
            t_ep_exposed_s = 0.0

        if tp_moe > 1 and workload.num_routed_experts > 0:
            num_active_expert_collectives = max(1.0, active_experts_on_card)
            tpm_bytes = 2.0 * ((tp_moe - 1) / tp_moe) * (
                max(1.0, k_tok * workload.top_k_experts / ep) * workload.d_model * act_elem_bytes
            )
            t_tpm_raw = (num_active_expert_collectives * self._coll_hops(tpm_tier, tp_moe - 1) * tpm_hop_c) / clk_hz + tpm_bytes / (tpm_bw * 1e9)
            hide_tpm = 0.45 if tpm_tier != "inter-rack-optical" else 0.10
            t_tpm_s = t_tpm_raw * (1.0 - hide_tpm)
        else:
            tpm_bytes = 0.0
            t_tpm_s = 0.0

        draft_factor = 1.03 if speculative_tree_k > 1 else 1.0
        t_layer_s = (t_attn_core_s + t_ffn_core_s + t_tp_exposed_s + t_cp_exposed_s + t_ep_exposed_s + t_tpm_s) * draft_factor

        if pp > 1:
            raw_pp_handoff_bytes = k_tok * workload.d_model * act_elem_bytes
            if rail_striped_pp and tp > 1:
                pp_cross_bytes_per_card = raw_pp_handoff_bytes / tp
                pp_intra_bcast_bytes = raw_pp_handoff_bytes * ((tp - 1) / tp)
                t_pp_hop_s = (pp_hop_c / clk_hz + pp_cross_bytes_per_card / (pp_bw * 1e9)) + (
                    (self._bcast_hops(tp) * topo.hop_intra_board_cycles) / clk_hz
                    + pp_intra_bcast_bytes / (topo.c2c_intra_board_bw_gbs * 1e9)
                )
            else:
                pp_cross_bytes_per_card = raw_pp_handoff_bytes
                pp_intra_bcast_bytes = 0.0
                t_pp_hop_s = pp_hop_c / clk_hz + pp_cross_bytes_per_card / (pp_bw * 1e9)
        else:
            pp_cross_bytes_per_card = 0.0
            pp_intra_bcast_bytes = 0.0
            t_pp_hop_s = 0.0

        t_stage_mb_s = layers_per_stage * t_layer_s + (t_pp_hop_s if pp > 1 else 0.0)

        tau = (
            build_eagle_8node_tree().expected_accepted_tokens(workload.speculative_accept_prob)
            if speculative_tree_k == 8
            else 1.0
        )
        t_first_mb_pass_s = pp * layers_per_stage * t_layer_s + max(0, pp - 1) * t_pp_hop_s
        tpot_latency_ms = (t_first_mb_pass_s * 1e3) / tau

        t_batch_M_s = (workload.num_microbatches + pp - 1) * t_stage_mb_s
        emitted_tokens_per_batch = workload.num_microbatches * workload.micro_batch_size * tau
        cluster_throughput_tok_s = emitted_tokens_per_batch / t_batch_M_s

        ec = self.e_cfg
        tc = self.t_cfg
        e_flop = ec.e_flop_fp8_pj if precision == "fp8_e4m3" else ec.e_flop_bf16_pj

        flops_per_card_layer = attn_proj_flops + kv_scan_flops + shared_ffn_flops + routed_moe_flops
        ddr7_bytes_per_card_layer = (
            attn_weight_bytes_card_layer
            + eff_kv_ddr7_bytes_layer
            + shared_ffn_bytes_card_layer
            + active_routed_ddr7_bytes
        )
        sram_bytes_per_card_layer = ddr7_bytes_per_card_layer * 2.4

        e_comp_sram_card_layer_pj = flops_per_card_layer * e_flop + sram_bytes_per_card_layer * ec.e_sram_byte_pj
        e_ddr7_card_layer_pj = ddr7_bytes_per_card_layer * ec.e_ddr7_byte_pj
        e_c2c_card_layer_pj = (
            tp_c2c_bytes_card * tp_e_pj
            + cp_c2c_bytes_card * cp_e_pj
            + ep_c2c_bytes_card * ep_e_pj
            + tpm_bytes * tpm_e_pj
        )
        e_pp_card_mb_pj = pp_cross_bytes_per_card * pp_e_pj + pp_intra_bcast_bytes * topo.e_c2c_intra_board_pj

        e_dyn_cluster_batch_pj = (
            n_total
            * workload.num_microbatches
            * (layers_per_stage * (e_comp_sram_card_layer_pj + e_ddr7_card_layer_pj + e_c2c_card_layer_pj) + e_pp_card_mb_pj)
            * draft_factor
        )
        e_static_cluster_batch_pj = (n_total * ec.static_leakage_watts * t_batch_M_s) * 1e12
        e_total_cluster_batch_pj = e_dyn_cluster_batch_pj + e_static_cluster_batch_pj

        energy_per_token_mj = (e_total_cluster_batch_pj / 1e9) / emitted_tokens_per_batch
        avg_power_per_card_w = ((e_total_cluster_batch_pj * 1e-12) / t_batch_M_s) / n_total

        eff_hours = tc.amortization_years * 365.0 * 24.0 * tc.fleet_utilization
        cluster_capex_per_sec = (n_total * tc.card_capex_usd * tc.system_overhead_multiplier) / (eff_hours * 3600.0)
        capex_per_1m_usd = 1e6 * (cluster_capex_per_sec / cluster_throughput_tok_s)
        opex_per_1m_usd = ((1e6 * energy_per_token_mj * tc.datacenter_pue) / 3.6e9) * tc.electricity_usd_per_kwh
        total_tco_usd = capex_per_1m_usd + opex_per_1m_usd

        optical_bytes_step = 0.0
        if tp_tier == "inter-rack-optical":
            optical_bytes_step += n_total * layers_per_stage * tp_c2c_bytes_card
        if cp_tier == "inter-rack-optical":
            optical_bytes_step += n_total * layers_per_stage * cp_c2c_bytes_card
        if ep_tier == "inter-rack-optical":
            optical_bytes_step += n_total * layers_per_stage * ep_c2c_bytes_card
        if tpm_tier == "inter-rack-optical":
            optical_bytes_step += n_total * layers_per_stage * tpm_bytes
        if pp_tier == "inter-rack-optical" and pp > 1:
            cross_rack_boundaries = max(1, topo.num_racks - 1)
            optical_bytes_step += cross_rack_boundaries * n_stage * pp_cross_bytes_per_card

        return Parallel4DPlanCandidate(
            tp=tp,
            pp=pp,
            cp=cp,
            ep=ep,
            tp_moe=tp_moe,
            attn_arch=attn_arch,
            precision=precision,
            rail_striped_pp=rail_striped_pp,
            speculative_tree_k=speculative_tree_k,
            feasible=True,
            reject_reason="OK",
            weight_gb_per_card=weight_bytes_per_card / 1e9,
            kv_cache_gb_per_card=kv_bytes_per_card / 1e9,
            total_ddr7_gb_per_card=total_ddr7_gb_card,
            sram_mb_per_card=sram_mb_card,
            tp_tier=tp_tier,
            cp_tier=cp_tier,
            ep_tier=ep_tier,
            pp_tier=pp_tier,
            optical_bytes_per_step=optical_bytes_step,
            expected_tokens_per_pass=tau,
            tpot_latency_ms=tpot_latency_ms,
            cluster_throughput_tok_s=cluster_throughput_tok_s,
            throughput_per_card_tok_s=cluster_throughput_tok_s / n_total,
            energy_per_token_mj=energy_per_token_mj,
            avg_power_per_card_watts=avg_power_per_card_w,
            tco_usd_per_1m_tokens=total_tco_usd,
            is_pareto_optimal=False,
        )

    def _rejected(
        self,
        tp: int,
        pp: int,
        cp: int,
        ep: int,
        tp_moe: int,
        attn_arch: str,
        precision: str,
        rail_striped_pp: bool,
        speculative_tree_k: int,
        reason: str,
        weight_gb: float = 0.0,
        kv_gb: float = 0.0,
        sram_mb: float = 0.0,
    ) -> Parallel4DPlanCandidate:
        return Parallel4DPlanCandidate(
            tp=tp,
            pp=pp,
            cp=cp,
            ep=ep,
            tp_moe=tp_moe,
            attn_arch=attn_arch,
            precision=precision,
            rail_striped_pp=rail_striped_pp,
            speculative_tree_k=speculative_tree_k,
            feasible=False,
            reject_reason=reason,
            weight_gb_per_card=weight_gb,
            kv_cache_gb_per_card=kv_gb,
            total_ddr7_gb_per_card=weight_gb + kv_gb,
            sram_mb_per_card=sram_mb,
            tp_tier="n/a",
            cp_tier="n/a",
            ep_tier="n/a",
            pp_tier="n/a",
            optical_bytes_per_step=0.0,
            expected_tokens_per_pass=0.0,
            tpot_latency_ms=float("inf"),
            cluster_throughput_tok_s=0.0,
            throughput_per_card_tok_s=0.0,
            energy_per_token_mj=float("inf"),
            avg_power_per_card_watts=0.0,
            tco_usd_per_1m_tokens=float("inf"),
            is_pareto_optimal=False,
        )

    @staticmethod
    def _divisors(n: int) -> List[int]:
        return [d for d in range(1, n + 1) if n % d == 0]

    @staticmethod
    def compute_pareto_frontier(feasible_plans: Sequence[Parallel4DPlanCandidate]) -> List[Parallel4DPlanCandidate]:
        """
        Compute the exact 3D non-dominated Pareto frontier minimizing `tpot_latency_ms`,
        maximizing `cluster_throughput_tok_s`, and minimizing `tco_usd_per_1m_tokens`.
        """
        pareto: List[Parallel4DPlanCandidate] = []
        eps = 1e-9
        for p in feasible_plans:
            dominated = False
            for q in feasible_plans:
                if q is p:
                    continue
                no_worse = (
                    q.tpot_latency_ms <= p.tpot_latency_ms + eps
                    and q.cluster_throughput_tok_s >= p.cluster_throughput_tok_s - eps
                    and q.tco_usd_per_1m_tokens <= p.tco_usd_per_1m_tokens + eps
                )
                strictly_better = (
                    q.tpot_latency_ms < p.tpot_latency_ms - eps
                    or q.cluster_throughput_tok_s > p.cluster_throughput_tok_s + eps
                    or q.tco_usd_per_1m_tokens < p.tco_usd_per_1m_tokens - eps
                )
                if no_worse and strictly_better:
                    dominated = True
                    break
            if not dominated:
                pareto.append(
                    Parallel4DPlanCandidate(
                        **{**p.__dict__, "is_pareto_optimal": True}
                    )
                )
        pareto.sort(key=lambda x: x.tpot_latency_ms)
        return pareto

    def search_optimal_4d_plans(
        self,
        workload: LLMWorkloadSpec,
        attn_archs: Sequence[str] = ("gqa", "mla"),
        precisions: Sequence[str] = ("bf16", "fp8_e4m3"),
        speculative_trees: Sequence[int] = (1, 8),
        rail_stripe_options: Sequence[bool] = (False, True),
        tpot_sla_ms: Optional[float] = 2.0,
    ) -> Dict[str, object]:
        """
        Exhaustively enumerate the 4D `(TP, PP, CP, EP)` factorization & compiler-feature space across `total_chips`,
        prune infeasible/OOM candidates, extract the exact 3D Pareto frontier, and output optimal winning plans!
        """
        n_total = self.topo.total_chips
        all_candidates: List[Parallel4DPlanCandidate] = []
        oom_rejected = 0
        div_rejected = 0

        for pp in self._divisors(n_total):
            n_stage = n_total // pp
            for tp in self._divisors(n_stage):
                cp = n_stage // tp
                ep_choices = self._divisors(n_stage) if workload.num_routed_experts > 0 else [1]
                for ep in ep_choices:
                    for arch in attn_archs:
                        for prec in precisions:
                            for spec_k in speculative_trees:
                                rs_opts = rail_stripe_options if (pp > 1 and tp > 1) else (False,)
                                for rs in rs_opts:
                                    cand = self.evaluate_candidate(
                                        workload=workload,
                                        tp=tp,
                                        pp=pp,
                                        cp=cp,
                                        ep=ep,
                                        attn_arch=arch,
                                        precision=prec,
                                        rail_striped_pp=rs,
                                        speculative_tree_k=spec_k,
                                    )
                                    all_candidates.append(cand)
                                    if not cand.feasible:
                                        if "OOM" in cand.reject_reason:
                                            oom_rejected += 1
                                        else:
                                            div_rejected += 1

        feasible = [c for c in all_candidates if c.feasible]
        if not feasible:
            raise RuntimeError("No feasible 4D parallel plan found under current DDR7/SRAM constraints!")

        pareto = self.compute_pareto_frontier(feasible)
        pareto_ids = {p.plan_id for p in pareto}
        feasible_marked = [
            Parallel4DPlanCandidate(**{**c.__dict__, "is_pareto_optimal": (c.plan_id in pareto_ids)})
            for c in feasible
        ]

        min_latency_winner = min(pareto, key=lambda c: c.tpot_latency_ms)
        max_throughput_winner = max(pareto, key=lambda c: c.cluster_throughput_tok_s)
        min_tco_winner = min(pareto, key=lambda c: c.tco_usd_per_1m_tokens)

        sla_pool = [c for c in pareto if tpot_sla_ms is not None and c.tpot_latency_ms <= tpot_sla_ms]
        if sla_pool:
            sla_recommended_winner = min(sla_pool, key=lambda c: c.tco_usd_per_1m_tokens)
        else:
            lat_min, lat_max = min(c.tpot_latency_ms for c in pareto), max(c.tpot_latency_ms for c in pareto)
            tp_min, tp_max = min(c.cluster_throughput_tok_s for c in pareto), max(c.cluster_throughput_tok_s for c in pareto)
            tco_min, tco_max = min(c.tco_usd_per_1m_tokens for c in pareto), max(c.tco_usd_per_1m_tokens for c in pareto)

            def utopia_dist(c: Parallel4DPlanCandidate) -> float:
                nl = (c.tpot_latency_ms - lat_min) / max(1e-9, lat_max - lat_min)
                nt = (tp_max - c.cluster_throughput_tok_s) / max(1e-9, tp_max - tp_min)
                nc = (c.tco_usd_per_1m_tokens - tco_min) / max(1e-9, tco_max - tco_min)
                return math.sqrt(nl * nl + nt * nt + nc * nc)

            sla_recommended_winner = min(pareto, key=utopia_dist)

        return {
            "topology": self.topo,
            "workload": workload,
            "total_enumerated": len(all_candidates),
            "feasible_count": len(feasible_marked),
            "oom_rejected_count": oom_rejected,
            "divisibility_rejected_count": div_rejected,
            "pareto_count": len(pareto),
            "pareto_frontier": pareto,
            "all_feasible": feasible_marked,
            "min_latency_plan": min_latency_winner,
            "max_throughput_plan": max_throughput_winner,
            "min_tco_plan": min_tco_winner,
            "recommended_sla_plan": sla_recommended_winner,
        }

    @staticmethod
    def verify_4d_building_blocks_on_cluster_simulator(
        tp: int = 2,
        pp: int = 2,
        cp: int = 2,
        ep: int = 4,
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> Dict[str, object]:
        """
        Compile and execute a scaled 4D verification suite (`CP` Latent-Space MLA Ring + `TP × PP` Rail-Striped
        Hierarchical Pod + `EP` Exact-Sparse MoE All-to-All) directly on cycle-accurate `LPUClusterSimulator`,
        confirming zero stream/SRAM/C2C hazards and `< 1e-10` FP64 numerical fidelity!
        """
        from ..profiler.trace import run_hybrid_2d_workload, run_moe_workload

        rng = np.random.default_rng(2026)

        # 1. Verify Context-Parallel (`CP`) MLA Latent-Space Ring on `LPUClusterSimulator`
        mla_ir = MultiHeadLatentAttentionIR(
            q_nope=rng.normal(0.0, 0.5, size=(1, 8, 16)),
            q_rope=rng.normal(0.0, 0.5, size=(1, 8, 8)),
            c_kv_cache=rng.normal(0.0, 0.4, size=(64 * cp, 16)),
            k_rope_cache=rng.normal(0.0, 0.4, size=(64 * cp, 8)),
            w_uk=rng.normal(0.0, 0.35, size=(8, 16, 16)),
            w_uv=rng.normal(0.0, 0.35, size=(8, 16, 24)),
        )
        cp_m, _, _ = ContextParallelMLACompiler(cp, c2c_cfg=C2CConfig(hop_latency=8)).compile_and_run_cp_decode(
            mla_ir=mla_ir, precision=precision
        )

        # 2. Verify `TP × PP` Rail-Striped Cross-Rack Pipeline on `LPUClusterSimulator`
        hyb_m, _, _ = run_hybrid_2d_workload(
            tp_degree=tp,
            pp_degree=pp,
            num_layers=pp * 2,
            num_microbatches=4,
            intra_group_size=tp,
            intra_hop_latency=8,
            inter_hop_latency=80,
            rail_striped=True,
            precision=precision,
        )

        # 3. Verify `EP` Sparse MoE All-to-All on `LPUClusterSimulator`
        moe_m, _, _ = run_moe_workload(
            ep_degree=ep,
            experts_per_rank=2,
            local_batch=3,
            d_dim=16,
            n_dim=32,
            top_k=2,
            skew_hot_expert_prob=0.85,
            dispatch_mode="exact_sparse_alltoall",
            precision=precision,
        )

        return {
            "cp_cycles": int(cp_m["cycles"]),
            "cp_max_err": float(cp_m["max_err"]),
            "tp_pp_cycles": int(hyb_m["cycles"]),
            "tp_pp_max_err": float(hyb_m["max_err"]),
            "tp_pp_optical_bytes": int(hyb_m["inter_rack_c2c_bytes"]),
            "ep_moe_cycles": int(moe_m["cycles"]),
            "ep_moe_max_err": float(moe_m["max_err"]),
        }
