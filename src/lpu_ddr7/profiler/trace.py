"""Workload execution harnesses, Roofline sweeps, Multi-Chip TP/PP/1F1B/PD-Disagg benchmarks, and Perfetto exporters."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..compiler.attention import (
    AttentionStreamingCompiler,
    FlashAttentionIR,
    GroupedQueryAttentionIR,
    numpy_attention_reference,
    numpy_gqa_reference,
)
from ..compiler.driver import DeterministicLPUCompiler
from ..compiler.ir import SwiGLUGraphIR, numpy_swiglu_reference
from ..compiler.pd_disaggregation import PDDisaggregatedScheduler, PDServingWorkloadSpec
from ..compiler.pipeline_parallel import (
    MultiLayerSwiGLUIR,
    MultiLayerTensorParallelCompiler,
    PipelineParallelCompiler,
    numpy_multilayer_backward_reference,
    numpy_multilayer_forward_reference,
)
from ..compiler.tensor_parallel import TensorParallelSwiGLUCompiler
from ..config import C2CConfig, ChipConfig, DDR7Config
from ..hardware.chip import LPUChipSimulator
from ..hardware.cluster import LPUClusterSimulator
from ..hardware.ddr7 import DDR7MemorySubsystem
from ..isa.bundle import VLIWBundle
from ..quantization import PrecisionMode, compute_quant_error_metrics


def run_swiglu_workload(
    batch_size: int = 8,
    opt_level: int = 2,
    k_dim: int = 32,
    n_dim: int = 32,
    d_dim: int = 16,
    seed: int = 42,
    precision: PrecisionMode = PrecisionMode.FP64,
    chip_cfg: Optional[ChipConfig] = None,
    ddr7_cfg: Optional[DDR7Config] = None,
) -> Tuple[Dict[str, object], LPUChipSimulator, List[VLIWBundle]]:
    c_cfg = chip_cfg or ChipConfig()
    m_cfg = ddr7_cfg or DDR7Config()
    w = c_cfg.tile_width

    rng = np.random.default_rng(seed)
    x_padded = np.zeros((w, k_dim), dtype=np.float64)
    x_real = rng.normal(0.0, 0.5, size=(batch_size, k_dim))
    x_padded[:batch_size, :] = x_real

    ir = SwiGLUGraphIR(
        x=x_real,
        w_gate=rng.normal(0.0, 0.35, size=(k_dim, n_dim)),
        w_up=rng.normal(0.0, 0.35, size=(k_dim, n_dim)),
        w_down_t=rng.normal(0.0, 0.35, size=(d_dim, n_dim)),
    )

    ddr7_hw = DDR7MemorySubsystem(m_cfg, tile_width=w)
    compiler = DeterministicLPUCompiler(ddr7_cfg=m_cfg, chip_cfg=c_cfg)
    tile_map = compiler.map_weights_to_ddr7(ir, ddr7_hw, precision=precision)
    program = compiler.compile_swiglu(ir, tile_map, opt_level=opt_level)

    chip = LPUChipSimulator(ddr7_hw, chip_cfg=c_cfg)
    chip.allocate_sram_slot("MEM0", "W_PING")
    chip.allocate_sram_slot("MEM0", "W_PONG")
    for i in range(k_dim // w):
        x_tile = x_padded[:, i * w : (i + 1) * w]
        chip.allocate_sram_slot("MEM0", f"X_{i}", init_data=x_tile, tag=f"X_{i}")
    for j in range(n_dim // w):
        chip.allocate_sram_slot("MEM1", f"HID_{j}")
    for m in range(d_dim // w):
        chip.allocate_sram_slot("MEM1", f"OUT_{m}")

    chip.run_program(program)

    out_tiles = [chip.read_sram_slot("MEM1", f"OUT_{m}")[:batch_size, :] for m in range(d_dim // w)]
    sim_out = np.concatenate(out_tiles, axis=1)
    ref_out = numpy_swiglu_reference(ir)
    q_err = compute_quant_error_metrics(sim_out, ref_out)

    if precision == PrecisionMode.FP64 and not np.allclose(sim_out, ref_out, atol=1e-10):
        raise AssertionError(f"SwiGLU FP64 verification failed: max_err={q_err['max_err']}")
    if precision != PrecisionMode.FP64 and q_err["cosine_sim"] < 0.995:
        raise AssertionError(f"SwiGLU {precision.value} cosine similarity too low: {q_err['cosine_sim']}")

    total_cycles = len(chip.gantt_trace)
    mxm_active = chip.stats["mxm_matvecs"] + chip.stats["mxm_weight_loads"]
    total_flops = 2 * batch_size * (2 * k_dim * n_dim + n_dim * d_dim)
    ddr7_bytes = ddr7_hw.total_bytes_transferred

    metrics: Dict[str, object] = {
        "workload": "swiglu",
        "precision": precision.value,
        "batch": batch_size,
        "opt_level": opt_level,
        "cycles": total_cycles,
        "total_flops": total_flops,
        "ddr7_bytes": ddr7_bytes,
        "arithmetic_intensity": total_flops / ddr7_bytes if ddr7_bytes > 0 else 0.0,
        "max_err": q_err["max_err"],
        "cosine_sim": q_err["cosine_sim"],
        "sqnr_db": q_err["sqnr_db"],
        "mxm_matvecs": chip.stats["mxm_matvecs"],
        "mxm_util_pct": 100.0 * mxm_active / total_cycles,
        "sxm_ops": chip.stats["sxm_ops"],
        "ddr7_bus_pct": 100.0 * len(ddr7_hw.active_bus_cycles) / total_cycles,
        "stream_hops": chip.stats["stream_hops"],
    }
    return metrics, chip, program


def run_tp_swiglu_workload(
    tp_degree: int = 4,
    batch_size: int = 1,
    k_dim: int = 32,
    n_dim: int = 64,
    d_dim: int = 64,
    opt_level: int = 2,
    allreduce_mode: str = "ring_stream_overlap",
    precision: PrecisionMode = PrecisionMode.FP64,
    seed: int = 42,
    chip_cfg: Optional[ChipConfig] = None,
    ddr7_cfg: Optional[DDR7Config] = None,
    c2c_cfg: Optional[C2CConfig] = None,
) -> Tuple[Dict[str, object], LPUClusterSimulator, List[List[VLIWBundle]]]:
    c_cfg = chip_cfg or ChipConfig()
    m_cfg = ddr7_cfg or DDR7Config()
    link_cfg = c2c_cfg or C2CConfig()
    w = c_cfg.tile_width

    rng = np.random.default_rng(seed)
    x_padded = np.zeros((w, k_dim), dtype=np.float64)
    x_real = rng.normal(0.0, 0.5, size=(batch_size, k_dim))
    x_padded[:batch_size, :] = x_real

    full_ir = SwiGLUGraphIR(
        x=x_real,
        w_gate=rng.normal(0.0, 0.35, size=(k_dim, n_dim)),
        w_up=rng.normal(0.0, 0.35, size=(k_dim, n_dim)),
        w_down_t=rng.normal(0.0, 0.35, size=(d_dim, n_dim)),
    )

    cluster = LPUClusterSimulator(tp_degree, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
    tp_compiler = TensorParallelSwiGLUCompiler(tp_degree, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
    rank_irs, rank_tmaps = tp_compiler.shard_and_load_weights(full_ir, cluster, precision=precision)
    programs, comp_info = tp_compiler.compile(
        rank_irs, rank_tmaps, opt_level=opt_level, allreduce_mode=allreduce_mode
    )

    n_local_tiles = (n_dim // tp_degree) // w
    d_tiles = d_dim // w
    for chip in cluster.chips:
        chip.allocate_sram_slot("MEM0", "W_PING")
        chip.allocate_sram_slot("MEM0", "W_PONG")
        for i in range(k_dim // w):
            x_tile = x_padded[:, i * w : (i + 1) * w]
            chip.allocate_sram_slot("MEM0", f"X_{i}", init_data=x_tile, tag=f"X_{i}")
        for j in range(n_local_tiles):
            chip.allocate_sram_slot("MEM1", f"HID_{j}")
        for m in range(d_tiles):
            chip.allocate_sram_slot("MEM1", f"OUT_{m}")

    cluster.run_per_rank_programs(programs)

    ref_out = numpy_swiglu_reference(full_ir)
    worst_max_err = 0.0
    min_cos_sim = 1.0
    for rank, chip in enumerate(cluster.chips):
        out_tiles = [chip.read_sram_slot("MEM1", f"OUT_{m}")[:batch_size, :] for m in range(d_tiles)]
        sim_out = np.concatenate(out_tiles, axis=1)
        q_err = compute_quant_error_metrics(sim_out, ref_out)
        worst_max_err = max(worst_max_err, q_err["max_err"])
        min_cos_sim = min(min_cos_sim, q_err["cosine_sim"])
        if precision == PrecisionMode.FP64 and not np.allclose(sim_out, ref_out, atol=1e-10):
            raise AssertionError(f"TP={tp_degree} Rank {rank} FP64 mismatch: max_err={q_err['max_err']}")
        if precision != PrecisionMode.FP64 and q_err["cosine_sim"] < 0.995:
            raise AssertionError(f"TP={tp_degree} Rank {rank} {precision.value} low cos_sim={q_err['cosine_sim']}")

    total_cycles = comp_info["total_cycles"]
    local_compute_cycles = comp_info["local_compute_cycles"]
    exposed_c2c_cycles = comp_info["exposed_c2c_cycles"]

    per_chip_ddr7_bytes = cluster.ddr7_nodes[0].total_bytes_transferred
    cluster_ddr7_bytes = sum(d.total_bytes_transferred for d in cluster.ddr7_nodes)
    per_link_c2c_bytes = cluster.c2c_ring.total_bytes_transferred // tp_degree if tp_degree > 1 else 0
    avg_mxm_util = float(
        np.mean(
            [
                100.0 * (ch.stats["mxm_matvecs"] + ch.stats["mxm_weight_loads"]) / total_cycles
                for ch in cluster.chips
            ]
        )
    )

    metrics: Dict[str, object] = {
        "workload": "tp_swiglu",
        "tp_degree": tp_degree,
        "allreduce_mode": allreduce_mode,
        "precision": precision.value,
        "batch": batch_size,
        "cycles": total_cycles,
        "local_compute_cycles": local_compute_cycles,
        "exposed_c2c_cycles": exposed_c2c_cycles,
        "exposed_c2c_pct": 100.0 * exposed_c2c_cycles / total_cycles,
        "per_chip_ddr7_bytes": per_chip_ddr7_bytes,
        "cluster_ddr7_bytes": cluster_ddr7_bytes,
        "per_link_c2c_bytes": per_link_c2c_bytes,
        "total_c2c_packets": cluster.c2c_ring.total_packets_sent,
        "avg_mxm_util_pct": avg_mxm_util,
        "max_err": worst_max_err,
        "cosine_sim": min_cos_sim,
    }
    return metrics, cluster, programs


def _build_multilayer_ir(
    num_layers: int,
    num_microbatches: int,
    microbatch_size: int,
    d_dim: int,
    n_dim: int,
    with_grads: bool,
    seed: int,
) -> MultiLayerSwiGLUIR:
    rng = np.random.default_rng(seed)
    scale_w = 0.42 / np.sqrt(max(1, d_dim / 8.0))
    layers = [
        SwiGLUGraphIR(
            x=np.zeros((microbatch_size, d_dim), dtype=np.float64),
            w_gate=rng.normal(0.0, scale_w, size=(d_dim, n_dim)),
            w_up=rng.normal(0.0, scale_w, size=(d_dim, n_dim)),
            w_down_t=rng.normal(0.0, scale_w, size=(d_dim, n_dim)),
        )
        for _ in range(num_layers)
    ]
    mbs = [rng.normal(0.0, 0.6, size=(microbatch_size, d_dim)) for _ in range(num_microbatches)]
    grads = [rng.normal(0.0, 0.5, size=(microbatch_size, d_dim)) for _ in range(num_microbatches)] if with_grads else None
    return MultiLayerSwiGLUIR(layers=layers, microbatches=mbs, grad_outputs=grads)


def run_pp_workload(
    pp_degree: int = 4,
    num_layers: int = 4,
    num_microbatches: int = 8,
    microbatch_size: int = 1,
    d_dim: int = 16,
    n_dim: int = 32,
    schedule_mode: str = "1f1b",
    precision: PrecisionMode = PrecisionMode.FP64,
    seed: int = 77,
    chip_cfg: Optional[ChipConfig] = None,
    ddr7_cfg: Optional[DDR7Config] = None,
    c2c_cfg: Optional[C2CConfig] = None,
) -> Tuple[Dict[str, object], LPUClusterSimulator, List[List[VLIWBundle]]]:
    """
    Compile and execute a cycle-accurate Multi-Chip Pipeline Parallel (`inference_microbatch`, `1f1b`, or `gpipe`)
    SwiGLU stack on `LPUClusterSimulator`, verifying exact forward outputs and analytical backward gradients.
    """
    c_cfg = chip_cfg or ChipConfig()
    m_cfg = ddr7_cfg or DDR7Config()
    link_cfg = c2c_cfg or C2CConfig()
    w = c_cfg.tile_width
    d_tiles = d_dim // w
    is_train = schedule_mode in ("1f1b", "gpipe")

    ir = _build_multilayer_ir(
        num_layers=num_layers,
        num_microbatches=num_microbatches,
        microbatch_size=microbatch_size,
        d_dim=d_dim,
        n_dim=n_dim,
        with_grads=is_train,
        seed=seed,
    )

    cluster = LPUClusterSimulator(pp_degree, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
    pp_comp = PipelineParallelCompiler(pp_degree, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
    programs, info = pp_comp.compile_and_prepare(ir, cluster, schedule_mode=schedule_mode, precision=precision)
    cluster.run_per_rank_programs(programs)

    if is_train:
        ref_outs, ref_dx0 = numpy_multilayer_backward_reference(ir)
    else:
        ref_outs = numpy_multilayer_forward_reference(ir)
        ref_dx0 = []

    fwd_max_err = 0.0
    fwd_min_cos = 1.0
    last_chip = cluster.chips[pp_degree - 1]
    for mb_idx in range(num_microbatches):
        tiles = [last_chip.read_sram_slot("MEM1", f"FINAL_OUT_MB{mb_idx}_{i}")[:microbatch_size, :] for i in range(d_tiles)]
        sim_y = np.concatenate(tiles, axis=1)
        q_err = compute_quant_error_metrics(sim_y, ref_outs[mb_idx])
        fwd_max_err = max(fwd_max_err, q_err["max_err"])
        fwd_min_cos = min(fwd_min_cos, q_err["cosine_sim"])
        if precision == PrecisionMode.FP64 and not np.allclose(sim_y, ref_outs[mb_idx], atol=1e-10):
            raise AssertionError(f"PP={pp_degree} ({schedule_mode}) MB {mb_idx} fwd mismatch: {q_err['max_err']}")

    bwd_max_err = 0.0
    bwd_min_cos = 1.0
    if is_train:
        first_chip = cluster.chips[0]
        for mb_idx in range(num_microbatches):
            tiles = [first_chip.read_sram_slot("MEM1", f"FINAL_DX_MB{mb_idx}_{i}")[:microbatch_size, :] for i in range(d_tiles)]
            sim_dx = np.concatenate(tiles, axis=1)
            q_err = compute_quant_error_metrics(sim_dx, ref_dx0[mb_idx])
            bwd_max_err = max(bwd_max_err, q_err["max_err"])
            bwd_min_cos = min(bwd_min_cos, q_err["cosine_sim"])
            if precision == PrecisionMode.FP64 and not np.allclose(sim_dx, ref_dx0[mb_idx], atol=1e-10):
                raise AssertionError(f"PP={pp_degree} ({schedule_mode}) MB {mb_idx} bwd dX0 mismatch: {q_err['max_err']}")

    total_cycles = int(info["total_cycles"])
    total_tokens = num_microbatches * microbatch_size
    avg_mxm_util = float(
        np.mean(
            [
                100.0 * (ch.stats["mxm_matvecs"] + ch.stats["mxm_weight_loads"]) / total_cycles
                for ch in cluster.chips
            ]
        )
    )

    metrics: Dict[str, object] = {
        "workload": "pipeline_parallel",
        "pp_degree": pp_degree,
        "num_layers": num_layers,
        "num_microbatches": num_microbatches,
        "microbatch_size": microbatch_size,
        "schedule_mode": schedule_mode,
        "precision": precision.value,
        "hop_latency": link_cfg.hop_latency,
        "cycles": total_cycles,
        "first_mb_latency_cycles": int(info["first_microbatch_latency_cycles"]),
        "throughput_mbs_per_mcycle": 1e6 * num_microbatches / total_cycles,
        "throughput_tok_per_mcycle": 1e6 * total_tokens / total_cycles,
        "stage0_saved_sram_slots": int(info["stage0_saved_sram_slots"]),
        "cluster_saved_sram_slots": int(info["cluster_saved_sram_slots"]),
        "theoretical_bubble_pct": 100.0 * float(info["theoretical_bubble_ratio"]),
        "c2c_total_bytes": cluster.c2c_ring.total_bytes_transferred,
        "per_chip_ddr7_bytes": cluster.ddr7_nodes[0].total_bytes_transferred,
        "avg_mxm_util_pct": avg_mxm_util,
        "fwd_max_err": fwd_max_err,
        "fwd_cosine_sim": fwd_min_cos,
        "bwd_max_err": bwd_max_err,
        "bwd_cosine_sim": bwd_min_cos,
    }
    return metrics, cluster, programs


def run_tp_vs_pp_hop_latency_frontier(
    hop_latencies: Sequence[int] = (4, 12, 36, 96, 240),
    num_chips: int = 4,
    num_layers: int = 4,
    stream_microbatches: int = 8,
    microbatch_size: int = 1,
    d_dim: int = 16,
    n_dim: int = 32,
    precision: PrecisionMode = PrecisionMode.BF16,
    seed: int = 2027,
) -> List[Dict[str, object]]:
    """
    Sweep C2C SerDes `hop_latency` across `num_chips` LPUs executing the exact same `num_layers`-layer SwiGLU stack,
    comparing `TP=num_chips` (intra-layer Ring All-Reduce every layer) vs. `PP=num_chips` (inter-layer P2P pipeline)
    on both Single-Request Latency (`M=1`) and Pipelined Multi-Microbatch Throughput (`M=stream_microbatches`).
    """
    c_cfg = ChipConfig()
    m_cfg = DDR7Config()
    w = c_cfg.tile_width
    d_tiles = d_dim // w

    ir_m1 = _build_multilayer_ir(num_layers, 1, microbatch_size, d_dim, n_dim, with_grads=False, seed=seed)
    ir_mm = _build_multilayer_ir(
        num_layers, stream_microbatches, microbatch_size, d_dim, n_dim, with_grads=False, seed=seed
    )
    ref_mm = numpy_multilayer_forward_reference(ir_mm)

    rows: List[Dict[str, object]] = []
    for hop in hop_latencies:
        link_cfg = C2CConfig(hop_latency=hop, elem_bytes=2)

        # 1) TP=num_chips on M=1 (single-request latency) and M=stream_microbatches (throughput)
        cl_tp1 = LPUClusterSimulator(num_chips, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
        tp_comp1 = MultiLayerTensorParallelCompiler(num_chips, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
        progs_tp1, info_tp1 = tp_comp1.compile_and_prepare(ir_m1, cl_tp1, precision=precision)
        cl_tp1.run_per_rank_programs(progs_tp1)

        cl_tpm = LPUClusterSimulator(num_chips, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
        tp_compm = MultiLayerTensorParallelCompiler(num_chips, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
        progs_tpm, info_tpm = tp_compm.compile_and_prepare(ir_mm, cl_tpm, precision=precision)
        cl_tpm.run_per_rank_programs(progs_tpm)

        # 2) PP=num_chips on M=1 and M=stream_microbatches
        cl_pp1 = LPUClusterSimulator(num_chips, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
        pp_comp1 = PipelineParallelCompiler(num_chips, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
        progs_pp1, info_pp1 = pp_comp1.compile_and_prepare(
            ir_m1, cl_pp1, schedule_mode="inference_microbatch", precision=precision
        )
        cl_pp1.run_per_rank_programs(progs_pp1)

        cl_ppm = LPUClusterSimulator(num_chips, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
        pp_compm = PipelineParallelCompiler(num_chips, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
        progs_ppm, info_ppm = pp_compm.compile_and_prepare(
            ir_mm, cl_ppm, schedule_mode="inference_microbatch", precision=precision
        )
        cl_ppm.run_per_rank_programs(progs_ppm)

        # Verify numerical fidelity on final microbatch for both TP and PP
        tp_y = np.concatenate(
            [cl_tpm.chips[0].read_sram_slot("MEM1", f"FINAL_OUT_MB{stream_microbatches-1}_{i}")[:microbatch_size, :] for i in range(d_tiles)],
            axis=1,
        )
        pp_y = np.concatenate(
            [cl_ppm.chips[num_chips-1].read_sram_slot("MEM1", f"FINAL_OUT_MB{stream_microbatches-1}_{i}")[:microbatch_size, :] for i in range(d_tiles)],
            axis=1,
        )
        if compute_quant_error_metrics(tp_y, ref_mm[-1])["cosine_sim"] < 0.995:
            raise AssertionError(f"TP={num_chips} frontier verification failed at hop={hop}")
        if compute_quant_error_metrics(pp_y, ref_mm[-1])["cosine_sim"] < 0.995:
            raise AssertionError(f"PP={num_chips} frontier verification failed at hop={hop}")

        tp_m1_c = int(info_tp1["total_cycles"])
        pp_m1_c = int(info_pp1["total_cycles"])
        tp_mm_c = int(info_tpm["total_cycles"])
        pp_mm_c = int(info_ppm["total_cycles"])

        total_toks = stream_microbatches * microbatch_size
        tp_tput = 1e6 * total_toks / tp_mm_c
        pp_tput = 1e6 * total_toks / pp_mm_c

        lat_winner = f"TP={num_chips}" if tp_m1_c <= pp_m1_c else f"PP={num_chips}"
        tput_winner = f"TP={num_chips}" if tp_tput >= pp_tput else f"PP={num_chips}"

        rows.append(
            {
                "hop_latency": hop,
                "tp_m1_latency_cycles": tp_m1_c,
                "pp_m1_latency_cycles": pp_m1_c,
                "tp_stream_cycles": tp_mm_c,
                "pp_stream_cycles": pp_mm_c,
                "tp_throughput_tok_per_mcycle": tp_tput,
                "pp_throughput_tok_per_mcycle": pp_tput,
                "pp_vs_tp_throughput_gain": pp_tput / tp_tput,
                "tp_c2c_bytes": cl_tpm.c2c_ring.total_bytes_transferred,
                "pp_c2c_bytes": cl_ppm.c2c_ring.total_bytes_transferred,
                "latency_winner": lat_winner,
                "throughput_winner": tput_winner,
            }
        )

    return rows


def run_pd_disaggregation_benchmark(
    hop_latency: int = 12,
    spec: Optional[PDServingWorkloadSpec] = None,
) -> Dict[str, Dict[str, object]]:
    """Compare Colocated serving vs. PD-Disaggregated (BF16 C2C KV Bridge vs. FP8 2x Packed C2C KV Bridge)."""
    c2c_cfg = C2CConfig(hop_latency=hop_latency, elem_bytes=2)
    sched = PDDisaggregatedScheduler(c2c_cfg=c2c_cfg)
    bf16_res = sched.evaluate_colocated_vs_disaggregated(spec=spec, kv_bridge_precision=PrecisionMode.BF16)
    fp8_res = sched.evaluate_colocated_vs_disaggregated(spec=spec, kv_bridge_precision=PrecisionMode.FP8_E4M3)
    return {"bf16_bridge": bf16_res, "fp8_bridge": fp8_res}


def run_attention_kv_workload(
    batch_size: int = 1,
    seq_len: int = 64,
    head_dim: int = 16,
    opt_level: int = 2,
    causal: bool = False,
    q_start_pos: Optional[int] = None,
    shuffle_pages: bool = True,
    seed: int = 7,
    precision: PrecisionMode = PrecisionMode.FP64,
    chip_cfg: Optional[ChipConfig] = None,
    ddr7_cfg: Optional[DDR7Config] = None,
) -> Tuple[Dict[str, object], LPUChipSimulator, List[VLIWBundle]]:
    c_cfg = chip_cfg or ChipConfig()
    m_cfg = ddr7_cfg or DDR7Config()
    w = c_cfg.tile_width

    rng = np.random.default_rng(seed)
    q_padded = np.zeros((w, head_dim), dtype=np.float64)
    q_real = rng.normal(0.0, 0.5, size=(batch_size, head_dim))
    q_padded[:batch_size, :] = q_real

    k_cache = rng.normal(0.0, 0.4, size=(seq_len, head_dim))
    v_cache = rng.normal(0.0, 0.4, size=(seq_len, head_dim))

    num_pages = seq_len // w
    perm = rng.permutation(num_pages * 2)[:num_pages].tolist() if shuffle_pages else list(range(num_pages))
    eff_q_start = (seq_len - batch_size) if (causal and q_start_pos is None) else (q_start_pos or 0)

    ir = FlashAttentionIR(
        q=q_real,
        k_cache=k_cache,
        v_cache=v_cache,
        causal=causal,
        q_start_pos=eff_q_start,
        page_table=perm,
    )

    ddr7_hw = DDR7MemorySubsystem(m_cfg, tile_width=w)
    compiler = AttentionStreamingCompiler(ddr7_cfg=m_cfg, chip_cfg=c_cfg)
    pages = compiler.map_kv_cache_to_ddr7(ir, ddr7_hw, precision=precision)
    program = compiler.compile_attention(ir, pages, opt_level=opt_level)

    chip = LPUChipSimulator(ddr7_hw, chip_cfg=c_cfg)
    chip.allocate_sram_slot("MEM0", "KV_PING")
    if opt_level > 0:
        chip.allocate_sram_slot("MEM0", "KV_PONG")
    for d_idx in range(head_dim // w):
        q_tile = q_padded[:, d_idx * w : (d_idx + 1) * w]
        chip.allocate_sram_slot("MEM0", f"Q_{d_idx}", init_data=q_tile, tag=f"Q_{d_idx}")

    chip.allocate_sram_slot("MEM1", "PROB")
    for d_idx in range(head_dim // w):
        chip.allocate_sram_slot("MEM1", f"ATTN_OUT_{d_idx}")

    chip.run_program(program)

    out_tiles = [chip.read_sram_slot("MEM1", f"ATTN_OUT_{d_idx}")[:batch_size, :] for d_idx in range(head_dim // w)]
    sim_out = np.concatenate(out_tiles, axis=1)
    ref_out = numpy_attention_reference(ir)
    q_err = compute_quant_error_metrics(sim_out, ref_out)

    if precision == PrecisionMode.FP64 and not np.allclose(sim_out, ref_out, atol=1e-10):
        raise AssertionError(f"Self-Attention FP64 verification failed: max_err={q_err['max_err']}")
    if precision != PrecisionMode.FP64 and q_err["cosine_sim"] < 0.998:
        raise AssertionError(f"Self-Attention {precision.value} cosine_sim too low: {q_err['cosine_sim']}")

    kv_sram_slots = [s for s in chip.mem0.slots if s.startswith("KV_")]
    total_cycles = len(chip.gantt_trace)
    mxm_active = chip.stats["mxm_matvecs"] + chip.stats["mxm_weight_loads"]

    metrics: Dict[str, object] = {
        "workload": "attention_kv",
        "precision": precision.value,
        "batch": batch_size,
        "seq_len": seq_len,
        "head_dim": head_dim,
        "num_kv_pages": num_pages,
        "kv_sram_slots": len(kv_sram_slots),
        "causal": causal,
        "opt_level": opt_level,
        "cycles": total_cycles,
        "max_err": q_err["max_err"],
        "cosine_sim": q_err["cosine_sim"],
        "sqnr_db": q_err["sqnr_db"],
        "mxm_matvecs": chip.stats["mxm_matvecs"],
        "mxm_util_pct": 100.0 * mxm_active / total_cycles,
        "vxm_ops": chip.stats["vxm_ops"],
        "sxm_ops": chip.stats["sxm_ops"],
        "ddr7_bus_pct": 100.0 * len(ddr7_hw.active_bus_cycles) / total_cycles,
        "stream_hops": chip.stats["stream_hops"],
        "ddr7_bytes": ddr7_hw.total_bytes_transferred,
    }
    return metrics, chip, program


def run_gqa_kv_workload(
    batch_size: int = 1,
    num_q_heads: int = 8,
    num_kv_heads: int = 2,
    seq_len: int = 64,
    head_dim: int = 16,
    opt_level: int = 2,
    fold_query_groups: bool = True,
    causal: bool = False,
    q_start_pos: Optional[int] = None,
    shuffle_pages: bool = True,
    seed: int = 19,
    precision: PrecisionMode = PrecisionMode.FP64,
    chip_cfg: Optional[ChipConfig] = None,
    ddr7_cfg: Optional[DDR7Config] = None,
) -> Tuple[Dict[str, object], LPUChipSimulator, List[VLIWBundle]]:
    c_cfg = chip_cfg or ChipConfig()
    m_cfg = ddr7_cfg or DDR7Config()
    w = c_cfg.tile_width

    rng = np.random.default_rng(seed)
    q_real = rng.normal(0.0, 0.5, size=(batch_size, num_q_heads, head_dim))
    k_cache = rng.normal(0.0, 0.4, size=(seq_len, num_kv_heads, head_dim))
    v_cache = rng.normal(0.0, 0.4, size=(seq_len, num_kv_heads, head_dim))

    num_pages = seq_len // w
    perm = rng.permutation(num_pages * 2)[:num_pages].tolist() if shuffle_pages else list(range(num_pages))
    eff_q_start = (seq_len - batch_size) if (causal and q_start_pos is None) else (q_start_pos or 0)

    ir = GroupedQueryAttentionIR(
        q=q_real,
        k_cache=k_cache,
        v_cache=v_cache,
        causal=causal,
        q_start_pos=eff_q_start,
        page_table=perm,
    )

    ddr7_hw = DDR7MemorySubsystem(m_cfg, tile_width=w)
    compiler = AttentionStreamingCompiler(ddr7_cfg=m_cfg, chip_cfg=c_cfg)
    per_head_pages = compiler.map_gqa_kv_cache_to_ddr7(ir, ddr7_hw, precision=precision)
    subgroups = compiler.build_gqa_subgroups(ir, fold_query_groups=fold_query_groups)
    program = compiler.compile_gqa(ir, per_head_pages, subgroups, opt_level=opt_level)

    chip = LPUChipSimulator(ddr7_hw, chip_cfg=c_cfg)
    chip.allocate_sram_slot("MEM0", "KV_PING")
    if opt_level > 0:
        chip.allocate_sram_slot("MEM0", "KV_PONG")
    chip.allocate_sram_slot("MEM1", "PROB")

    d_tiles = head_dim // w
    for sg in subgroups:
        q_pad = np.zeros((w, head_dim), dtype=np.float64)
        q_pad[: sg.num_rows, :] = sg.q_matrix
        for d_idx in range(d_tiles):
            slot_name = f"{sg.q_slot_prefix}_{d_idx}"
            chip.allocate_sram_slot(
                "MEM0", slot_name, init_data=q_pad[:, d_idx * w : (d_idx + 1) * w], tag=slot_name
            )
            chip.allocate_sram_slot("MEM1", f"{sg.out_slot_prefix}_{d_idx}")

    chip.run_program(program)

    sim_out = np.zeros((batch_size, num_q_heads, head_dim), dtype=np.float64)
    for sg in subgroups:
        sg_tiles = [
            chip.read_sram_slot("MEM1", f"{sg.out_slot_prefix}_{d_idx}")[: sg.num_rows, :]
            for d_idx in range(d_tiles)
        ]
        sg_mat = np.concatenate(sg_tiles, axis=1)
        for r_idx, (b_idx, q_h_idx) in enumerate(sg.row_mapping):
            sim_out[b_idx, q_h_idx, :] = sg_mat[r_idx, :]

    ref_out = numpy_gqa_reference(ir)
    q_err = compute_quant_error_metrics(sim_out, ref_out)

    if precision == PrecisionMode.FP64 and not np.allclose(sim_out, ref_out, atol=1e-10):
        raise AssertionError(f"GQA FP64 verification failed: max_err={q_err['max_err']}")
    if precision != PrecisionMode.FP64 and q_err["cosine_sim"] < 0.998:
        raise AssertionError(f"GQA {precision.value} cosine_sim too low: {q_err['cosine_sim']}")

    kv_sram_slots = [s for s in chip.mem0.slots if s.startswith("KV_")]
    total_cycles = len(chip.gantt_trace)
    mxm_active = chip.stats["mxm_matvecs"] + chip.stats["mxm_weight_loads"]

    total_flops = 4 * batch_size * num_q_heads * seq_len * head_dim
    ddr7_bytes = ddr7_hw.total_bytes_transferred
    arith_intensity = total_flops / ddr7_bytes if ddr7_bytes > 0 else 0.0

    metrics: Dict[str, object] = {
        "workload": "gqa_kv",
        "precision": precision.value,
        "batch": batch_size,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "group_size": ir.group_size,
        "fold_query_groups": fold_query_groups,
        "seq_len": seq_len,
        "head_dim": head_dim,
        "kv_sram_slots": len(kv_sram_slots),
        "opt_level": opt_level,
        "cycles": total_cycles,
        "total_flops": total_flops,
        "ddr7_bytes": ddr7_bytes,
        "arithmetic_intensity": arith_intensity,
        "flops_per_cycle": total_flops / total_cycles,
        "mxm_matvecs": chip.stats["mxm_matvecs"],
        "mxm_gemv_pct": 100.0 * chip.stats["mxm_matvecs"] / total_cycles,
        "mxm_util_pct": 100.0 * mxm_active / total_cycles,
        "ddr7_bus_pct": 100.0 * len(ddr7_hw.active_bus_cycles) / total_cycles,
        "stream_hops": chip.stats["stream_hops"],
        "max_err": q_err["max_err"],
        "cosine_sim": q_err["cosine_sim"],
        "sqnr_db": q_err["sqnr_db"],
    }
    return metrics, chip, program


def run_ddr7_bandwidth_knee_sweep(
    burst_gaps: Sequence[int] = (1, 2, 3, 4, 6, 8),
    num_q_heads: int = 8,
    num_kv_heads: int = 2,
    seq_len: int = 64,
    head_dim: int = 16,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    base_ddr7 = DDR7Config()

    for gap in burst_gaps:
        cfg = dataclasses.replace(
            base_ddr7,
            t_ccd_s=gap,
            t_ccd_l=max(base_ddr7.t_ccd_l, gap + 2),
            ref_period=max(base_ddr7.ref_period, 400 + gap * 30),
        )
        agg_bw_gbs = 2048.0 / gap

        m_bf16, _, _ = run_gqa_kv_workload(
            batch_size=1,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            seq_len=seq_len,
            head_dim=head_dim,
            opt_level=2,
            precision=PrecisionMode.BF16,
            ddr7_cfg=cfg,
        )
        m_fp8, _, _ = run_gqa_kv_workload(
            batch_size=1,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            seq_len=seq_len,
            head_dim=head_dim,
            opt_level=2,
            precision=PrecisionMode.FP8_E4M3,
            ddr7_cfg=cfg,
        )
        m_int8, _, _ = run_gqa_kv_workload(
            batch_size=1,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            seq_len=seq_len,
            head_dim=head_dim,
            opt_level=2,
            precision=PrecisionMode.INT8,
            ddr7_cfg=cfg,
        )

        bf16_c = int(m_bf16["cycles"])
        fp8_c = int(m_fp8["cycles"])
        int8_c = int(m_int8["cycles"])
        fp8_sp = bf16_c / fp8_c

        if fp8_sp < 1.12:
            regime = "Compute / On-Chip Stream Bound"
        elif fp8_sp < 1.40:
            regime = "BF16 Ridge Knee (FP8 Still Compute-Bound)"
        else:
            regime = "DDR7 Memory-Bandwidth Bound"

        rows.append(
            {
                "burst_gap_cycles": gap,
                "eff_ddr7_bw_gbs": agg_bw_gbs,
                "bf16_cycles": bf16_c,
                "fp8_cycles": fp8_c,
                "int8_cycles": int8_c,
                "fp8_speedup_vs_bf16": fp8_sp,
                "bf16_ai": float(m_bf16["arithmetic_intensity"]),
                "fp8_ai": float(m_fp8["arithmetic_intensity"]),
                "bf16_ddr7_bus_pct": float(m_bf16["ddr7_bus_pct"]),
                "fp8_ddr7_bus_pct": float(m_fp8["ddr7_bus_pct"]),
                "bf16_cos_sim": float(m_bf16["cosine_sim"]),
                "fp8_cos_sim": float(m_fp8["cosine_sim"]),
                "int8_cos_sim": float(m_int8["cosine_sim"]),
                "fp8_sqnr_db": float(m_fp8["sqnr_db"]),
                "int8_sqnr_db": float(m_int8["sqnr_db"]),
                "regime": regime,
            }
        )
    return rows


def format_ascii_gantt(
    chip: LPUChipSimulator, start_cycle: Optional[int] = None, width: int = 80, include_c2c: bool = False
) -> str:
    """Render a compact cycle-level spatial slice utilization Gantt diagram."""
    total = len(chip.gantt_trace)
    has_c2c = include_c2c or any(r.get("C2C", ".") != "." for r in chip.gantt_trace)
    if start_cycle is None:
        if has_c2c:
            c2c_cycles = [idx for idx, r in enumerate(chip.gantt_trace) if r.get("C2C", ".") != "."]
            start_c = max(0, (c2c_cycles[0] - 25) if c2c_cycles else 0)
        else:
            sxm_cycles = [idx for idx, r in enumerate(chip.gantt_trace) if r["SXM"] != "."]
            start_c = max(0, (sxm_cycles[0] - 8) if sxm_cycles else min(30, max(0, total - width)))
    else:
        start_c = max(0, start_cycle)
    end_c = min(start_c + width, total)

    units = ["DMA", "MEM0", "SXM", "MXM", "VXM", "MEM1"] + (["C2C"] if has_c2c else [])
    lines = [
        f"Spatial Pipeline Gantt (Cycles {start_c}..{end_c - 1}):",
        "Legend: [DMA] I/W/B | [MEM] R/W | [SXM] i/T/d/D | [MXM] L/M/o | [VXM] A/S/l/b/g/P/U/N | "
        "[C2C] T=Send P=Pack2Send F=RecvAccFwd R=RecvAcc W/U=RecvWrite",
    ]
    header_tens = "".join(str((c // 10) % 10) if c % 5 == 0 else " " for c in range(start_c, end_c))
    lines.append(f"Cycle({start_c:03d}..{end_c - 1:03d}): {header_tens}")
    for unit in units:
        row_str = "".join(chip.gantt_trace[c].get(unit, ".") for c in range(start_c, end_c))
        lines.append(f"{unit:<15}: {row_str}")
    return "\n".join(lines)


def export_perfetto_trace(chip: LPUChipSimulator, out_path: str | Path) -> Path:
    """Export single-chip cycle-accurate activity to Chrome Trace Event Format JSON."""
    tid_map = {
        "DMA_ISSUE": 1,
        "DMA_WRITEBACK": 2,
        "MEM0": 3,
        "SXM": 4,
        "MXM": 5,
        "VXM": 6,
        "MEM1": 7,
    }
    events = []
    for name, tid in tid_map.items():
        events.append(
            {"name": "thread_name", "ph": "M", "pid": 1, "tid": tid, "args": {"name": f"Slice::{name}"}}
        )

    for cycle, unit, detail in chip.cycle_events:
        events.append(
            {
                "name": detail,
                "cat": unit,
                "ph": "X",
                "pid": 1,
                "tid": tid_map[unit],
                "ts": cycle * 1.0,
                "dur": 0.9,
                "args": {"cycle": cycle},
            }
        )

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "ns"}, indent=2), encoding="utf-8")
    return dest


def export_cluster_perfetto_trace(cluster: LPUClusterSimulator, out_path: str | Path) -> Path:
    """Export multi-chip lockstep cluster activity + C2C Ring/Pipeline waves to Chrome/Perfetto JSON."""
    tid_map = {
        "DMA_ISSUE": 1,
        "DMA_WRITEBACK": 2,
        "MEM0": 3,
        "SXM": 4,
        "MXM": 5,
        "VXM": 6,
        "MEM1": 7,
        "C2C": 8,
    }
    events = []
    for rank, chip in enumerate(cluster.chips):
        pid = rank + 1
        events.append(
            {"name": "process_name", "ph": "M", "pid": pid, "tid": 0, "args": {"name": f"LPU Rank #{rank}"}}
        )
        for name, tid in tid_map.items():
            events.append(
                {"name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": f"Slice::{name}"}}
            )
        for cycle, unit, detail in chip.cycle_events:
            events.append(
                {
                    "name": detail,
                    "cat": unit,
                    "ph": "X",
                    "pid": pid,
                    "tid": tid_map[unit],
                    "ts": cycle * 1.0,
                    "dur": 0.9,
                    "args": {"rank": rank, "cycle": cycle},
                }
            )

    for cycle, rank, detail in cluster.c2c_events:
        events.append(
            {
                "name": detail,
                "cat": "C2C",
                "ph": "X",
                "pid": rank + 1,
                "tid": tid_map["C2C"],
                "ts": cycle * 1.0,
                "dur": 0.9,
                "args": {"rank": rank, "cycle": cycle},
            }
        )

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "ns"}, indent=2), encoding="utf-8")
    return dest


def run_hybrid_2d_workload(
    tp_degree: int = 4,
    pp_degree: int = 2,
    num_layers: int = 8,
    num_microbatches: int = 8,
    microbatch_size: int = 1,
    d_dim: int = 32,
    n_dim: int = 64,
    intra_group_size: int = 4,
    intra_hop_latency: int = 8,
    inter_hop_latency: int = 160,
    rail_striped: bool = True,
    precision: PrecisionMode = PrecisionMode.BF16,
    seed: int = 2028,
) -> Tuple[Dict[str, object], LPUClusterSimulator, List[List[VLIWBundle]]]:
    """
    Compile and execute a 2D Hybrid `(TP_intra × PP_inter)` SwiGLU stack across `TP * PP` LPUs on a
    2-tier hierarchical C2C pod (`intra_hop_latency` inside each board of `intra_group_size` chips,
    `inter_hop_latency` across boards/racks).
    """
    from ..compiler.hybrid_2d import Hybrid2DPipelineTPCompiler

    c_cfg = ChipConfig()
    m_cfg = DDR7Config()
    link_cfg = C2CConfig(
        hop_latency=intra_hop_latency,
        elem_bytes=2,
        intra_group_size=intra_group_size,
        inter_hop_latency=inter_hop_latency,
    )
    w = c_cfg.tile_width
    d_tiles = d_dim // w
    num_chips = tp_degree * pp_degree

    ir = _build_multilayer_ir(
        num_layers=num_layers,
        num_microbatches=num_microbatches,
        microbatch_size=microbatch_size,
        d_dim=d_dim,
        n_dim=n_dim,
        with_grads=False,
        seed=seed,
    )
    ref_outs = numpy_multilayer_forward_reference(ir)

    cluster = LPUClusterSimulator(num_chips, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
    comp = Hybrid2DPipelineTPCompiler(tp_degree, pp_degree, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
    programs, info = comp.compile_and_prepare(ir, cluster, precision=precision, rail_striped=rail_striped)
    cluster.run_per_rank_programs(programs)

    # Verify all TP lanes on the final PP stage hold exact matching outputs for all M microbatches
    max_err = 0.0
    min_cos = 1.0
    final_stage_ranks = [((pp_degree - 1) * tp_degree + r) for r in range(tp_degree)]
    for g_rank in final_stage_ranks:
        ch = cluster.chips[g_rank]
        for mb_idx in range(num_microbatches):
            tiles = [ch.read_sram_slot("MEM1", f"FINAL_OUT_MB{mb_idx}_{i}")[:microbatch_size, :] for i in range(d_tiles)]
            sim_y = np.concatenate(tiles, axis=1)
            q_err = compute_quant_error_metrics(sim_y, ref_outs[mb_idx])
            max_err = max(max_err, q_err["max_err"])
            min_cos = min(min_cos, q_err["cosine_sim"])
            if precision == PrecisionMode.FP64 and not np.allclose(sim_y, ref_outs[mb_idx], atol=1e-10):
                raise AssertionError(
                    f"2D Hybrid TP={tp_degree}xPP={pp_degree} Rank {g_rank} MB {mb_idx} mismatch: {q_err['max_err']}"
                )
            if precision != PrecisionMode.FP64 and q_err["cosine_sim"] < 0.99:
                raise AssertionError(
                    f"2D Hybrid TP={tp_degree}xPP={pp_degree} Rank {g_rank} low cos_sim={q_err['cosine_sim']}"
                )

    total_cycles = int(info["total_cycles"])
    first_mb_lat = int(info["first_microbatch_latency_cycles"])
    total_toks = num_microbatches * microbatch_size

    metrics: Dict[str, object] = {
        "workload": "hybrid_2d",
        "tp_degree": tp_degree,
        "pp_degree": pp_degree,
        "num_chips": num_chips,
        "rail_striped": rail_striped,
        "intra_hop_latency": intra_hop_latency,
        "inter_hop_latency": inter_hop_latency,
        "cycles": total_cycles,
        "first_mb_latency_cycles": first_mb_lat,
        "throughput_tok_per_mcycle": 1e6 * total_toks / total_cycles,
        "intra_board_c2c_bytes": cluster.c2c_ring.intra_group_bytes,
        "inter_rack_c2c_bytes": cluster.c2c_ring.inter_group_bytes,
        "total_c2c_bytes": cluster.c2c_ring.total_bytes_transferred,
        "per_chip_ddr7_bytes": cluster.ddr7_nodes[0].total_bytes_transferred,
        "max_err": max_err,
        "cosine_sim": min_cos,
    }
    return metrics, cluster, programs


def run_hybrid_2d_pod_sweep(
    intra_hop_latency: int = 8,
    inter_hop_latency: int = 160,
    intra_group_size: int = 4,
    num_layers: int = 8,
    num_microbatches: int = 8,
    d_dim: int = 32,
    n_dim: int = 64,
    precision: PrecisionMode = PrecisionMode.BF16,
) -> List[Dict[str, object]]:
    """
    Compare all 2D factorizations of an 8-LPU 2-Board Hierarchical Pod (`4 LPUs/board`):
    `(TP=8×PP=1)`, `(TP=1×PP=8)`, `(TP=2×PP=4)`, `(TP=4×PP=2 Unstriped)`, and `(TP=4×PP=2 Rail-Striped)`.
    """
    configs = [
        (8, 1, False, "Pure TP=8 x PP=1 (Cross-Rack Ring Every Layer)"),
        (1, 8, False, "Pure TP=1 x PP=8 (8-Stage Deep Pipeline)"),
        (2, 4, True, "2D Hybrid TP=2 x PP=4 (Sub-Board TP + 4-Stage PP)"),
        (4, 2, False, "2D Hybrid TP=4 x PP=2 (Board-Aligned, Unstriped)"),
        (4, 2, True, "2D Hybrid TP=4 x PP=2 (Board-Aligned + Rail-Striped)"),
    ]
    rows: List[Dict[str, object]] = []
    for tp_d, pp_d, striped, label in configs:
        m, _, _ = run_hybrid_2d_workload(
            tp_degree=tp_d,
            pp_degree=pp_d,
            num_layers=num_layers,
            num_microbatches=num_microbatches,
            d_dim=d_dim,
            n_dim=n_dim,
            intra_group_size=intra_group_size,
            intra_hop_latency=intra_hop_latency,
            inter_hop_latency=inter_hop_latency,
            rail_striped=striped,
            precision=precision,
        )
        m["label"] = label
        rows.append(m)
    return rows


def run_moe_workload(
    ep_degree: int = 4,
    experts_per_rank: int = 2,
    local_batch: int = 4,
    d_dim: int = 16,
    n_dim: int = 32,
    top_k: int = 2,
    skew_hot_expert_prob: float = 0.0,
    dispatch_mode: str = "exact_sparse_alltoall",
    precision: PrecisionMode = PrecisionMode.FP64,
    hop_latency: int = 12,
    seed: int = 512,
) -> Tuple[Dict[str, object], LPUClusterSimulator, List[List[VLIWBundle]]]:
    """
    Compile and execute an Expert-Parallel Mixture-of-Experts (`MoE`) layer over zero-FIFO C2C All-to-All,
    verifying every rank's output against `numpy_moe_reference`.
    """
    from ..compiler.moe_alltoall import (
        MoEDeterministicAllToAllCompiler,
        build_synthetic_moe_ir,
        numpy_moe_reference,
    )

    c_cfg = ChipConfig()
    m_cfg = DDR7Config()
    link_cfg = C2CConfig(hop_latency=hop_latency, elem_bytes=2)
    w = c_cfg.tile_width
    d_tiles = d_dim // w

    ir = build_synthetic_moe_ir(
        ep_degree=ep_degree,
        experts_per_rank=experts_per_rank,
        local_batch=local_batch,
        d_dim=d_dim,
        n_dim=n_dim,
        top_k=top_k,
        skew_hot_expert_prob=skew_hot_expert_prob,
        seed=seed,
    )
    ref_outs = numpy_moe_reference(ir)

    cluster = LPUClusterSimulator(ep_degree, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
    moe_comp = MoEDeterministicAllToAllCompiler(ep_degree, ddr7_cfg=m_cfg, chip_cfg=c_cfg, c2c_cfg=link_cfg)
    programs, info = moe_comp.compile_and_prepare(
        ir, cluster, dispatch_mode=dispatch_mode, precision=precision
    )
    cluster.run_per_rank_programs(programs)

    max_err = 0.0
    min_cos = 1.0
    for r in range(ep_degree):
        tiles = [cluster.chips[r].read_sram_slot("MEM1", f"MOE_OUT_{i}")[:local_batch, :] for i in range(d_tiles)]
        sim_y = np.concatenate(tiles, axis=1)
        q_err = compute_quant_error_metrics(sim_y, ref_outs[r])
        max_err = max(max_err, q_err["max_err"])
        min_cos = min(min_cos, q_err["cosine_sim"])
        if precision == PrecisionMode.FP64 and not np.allclose(sim_y, ref_outs[r], atol=1e-10):
            raise AssertionError(f"MoE EP={ep_degree} ({dispatch_mode}) Rank {r} FP64 mismatch: {q_err['max_err']}")
        if precision != PrecisionMode.FP64 and q_err["cosine_sim"] < 0.995:
            raise AssertionError(f"MoE EP={ep_degree} ({dispatch_mode}) Rank {r} low cos_sim={q_err['cosine_sim']}")

    total_cycles = int(info["total_cycles"])
    global_tokens = ep_degree * local_batch
    cluster_ddr7_bytes = sum(d.total_bytes_transferred for d in cluster.ddr7_nodes)

    metrics: Dict[str, object] = {
        "workload": "moe_alltoall",
        "ep_degree": ep_degree,
        "num_experts": ir.num_experts,
        "top_k": top_k,
        "dispatch_mode": dispatch_mode,
        "skew_prob": skew_hot_expert_prob,
        "precision": precision.value,
        "cycles": total_cycles,
        "throughput_tok_per_mcycle": 1e6 * global_tokens / total_cycles,
        "active_experts": int(info["active_experts"]),
        "skipped_experts": int(info["skipped_experts"]),
        "straggler_ratio": float(info["straggler_imbalance_ratio"]),
        "cluster_ddr7_bytes": cluster_ddr7_bytes,
        "c2c_alltoall_bytes": cluster.c2c_ring.total_bytes_transferred,
        "max_err": max_err,
        "cosine_sim": min_cos,
    }
    return metrics, cluster, programs


def run_moe_routing_benchmark() -> List[Dict[str, object]]:
    """
    Compare Static Capacity-Padded MoE vs. Groq-Style Metadata-Compiled Exact Sparse All-to-All MoE
    across Balanced Uniform Routing (`skew=0.0`) and Hot-Expert Skewed Routing (`skew=1.0`), plus FP8 Experts.
    """
    cases = [
        (0.0, "capacity_padded_static", PrecisionMode.BF16, "Balanced Top-2 | Static Capacity-Padded | BF16"),
        (0.0, "exact_sparse_alltoall", PrecisionMode.BF16, "Balanced Top-2 | Exact Sparse All-to-All | BF16"),
        (1.0, "capacity_padded_static", PrecisionMode.BF16, "Hot-Skew Top-2 | Static Capacity-Padded | BF16"),
        (1.0, "exact_sparse_alltoall", PrecisionMode.BF16, "Hot-Skew Top-2 | Exact Sparse + DDR7 Skip | BF16"),
        (1.0, "exact_sparse_alltoall", PrecisionMode.FP8_E4M3, "Hot-Skew Top-2 | Exact Sparse + DDR7 Skip | FP8"),
    ]
    rows: List[Dict[str, object]] = []
    for skew, mode, prec, label in cases:
        m, _, _ = run_moe_workload(
            ep_degree=4,
            experts_per_rank=2,
            local_batch=3,
            d_dim=16,
            n_dim=32,
            top_k=2,
            skew_hot_expert_prob=skew,
            dispatch_mode=mode,
            precision=prec,
        )
        m["label"] = label
        rows.append(m)
    return rows


def run_speculative_and_tco_roofline_benchmark(
    token_accept_prob: float = 0.78,
    prefix_seq_len: int = 24,
) -> List[Dict[str, object]]:
    """
    Compare Standard Autoregressive Single-Token Decode (`K=1`) vs. Linear Chain Speculative (`K=4`)
    vs. EAGLE-8 Multi-Branch Tree-Masked Speculative Verification (`K=8`, BF16 & FP8_E4M3) across:
    - FFN & Full-Layer Roofline Arithmetic Intensity (`FLOP / DDR7 Byte`),
    - Expected Accepted Tokens per Verification Step `E[tau]`,
    - Effective Cycles per Accepted Token & End-to-End Speedup,
    - Per-Token Silicon Energy (`mJ / token` & Off-Chip DDR7 Energy Share %),
    - Datacenter TCO (`$ / 1M Output Tokens`).
    """
    from ..compiler.speculative_decoding import (
        SpeculativeTreeDecodingCompiler,
        SpeculativeTreeTopology,
        build_chain_speculative_tree,
        build_eagle_8node_tree,
    )
    from .energy_tco import LPUDDR7EnergyTCORooflineEvaluator

    ar1_tree = SpeculativeTreeTopology(name="Autoregressive (B=1)", parents=(-1,))
    chain4_tree = build_chain_speculative_tree(4)
    eagle8_tree = build_eagle_8node_tree()

    spec_comp = SpeculativeTreeDecodingCompiler()
    tco_eval = LPUDDR7EnergyTCORooflineEvaluator()

    configs = [
        (ar1_tree, PrecisionMode.BF16, 0, "Autoregressive B=1  | BF16     | No Draft"),
        (ar1_tree, PrecisionMode.FP8_E4M3, 0, "Autoregressive B=1  | FP8_E4M3 | SXM Dequant"),
        (chain4_tree, PrecisionMode.BF16, 18, "Speculative Chain-4 | BF16     | Linear Draft"),
        (eagle8_tree, PrecisionMode.BF16, 24, "Speculative Tree-8  | BF16     | 8-Bit TreeMask"),
        (eagle8_tree, PrecisionMode.FP8_E4M3, 24, "Speculative Tree-8  | FP8_E4M3 | TreeMask + FP8"),
    ]

    rows: List[Dict[str, object]] = []
    base_eff_cyc: Optional[float] = None

    for tree, prec, draft_cyc, label in configs:
        sim_m = spec_comp.run_layer_verification(
            tree=tree,
            prefix_seq_len=prefix_seq_len,
            draft_overhead_cycles=draft_cyc,
            precision=prec,
        )
        e_tau = 1.0 if tree.num_nodes == 1 else tree.expected_accepted_tokens(token_accept_prob)
        tco_m = tco_eval.evaluate_decoding_mode(sim_m, expected_accepted_tokens=e_tau)
        eff_c = float(tco_m["eff_cycles_per_accepted_token"])
        if base_eff_cyc is None:
            base_eff_cyc = eff_c

        merged = {
            **sim_m,
            **tco_m,
            "label": label,
            "token_speedup_vs_ar_bf16": float(base_eff_cyc / eff_c),
        }
        rows.append(merged)

    return rows


def run_mla_kv_workload(
    batch_size: int = 1,
    num_q_heads: int = 8,
    seq_len: int = 64,
    d_nope: int = 16,
    d_rope: int = 8,
    d_latent: int = 16,
    d_v: int = 24,
    absorb_matrices: bool = True,
    opt_level: int = 2,
    causal: bool = False,
    q_start_pos: Optional[int] = None,
    shuffle_pages: bool = True,
    seed: int = 42,
    precision: PrecisionMode = PrecisionMode.FP64,
    chip_cfg: Optional[ChipConfig] = None,
    ddr7_cfg: Optional[DDR7Config] = None,
) -> Tuple[Dict[str, object], LPUChipSimulator, List[VLIWBundle]]:
    """Compile and execute DeepSeek-style Multi-Head Latent Attention (MLA) over Paged Off-Chip DDR7 Latent KV-Cache."""
    from ..compiler.mla import MLAStreamingCompiler, MultiHeadLatentAttentionIR

    c_cfg = chip_cfg or ChipConfig()
    m_cfg = ddr7_cfg or DDR7Config()
    w = c_cfg.tile_width

    rng = np.random.default_rng(seed)
    q_nope = rng.normal(0.0, 0.5, size=(batch_size, num_q_heads, d_nope))
    q_rope = rng.normal(0.0, 0.5, size=(batch_size, num_q_heads, d_rope))
    c_kv = rng.normal(0.0, 0.4, size=(seq_len, d_latent))
    k_rope = rng.normal(0.0, 0.4, size=(seq_len, d_rope))
    w_uk = rng.normal(0.0, 0.35, size=(num_q_heads, d_latent, d_nope))
    w_uv = rng.normal(0.0, 0.35, size=(num_q_heads, d_latent, d_v))

    num_pages = seq_len // w
    perm = rng.permutation(num_pages * 2)[:num_pages].tolist() if shuffle_pages else list(range(num_pages))
    eff_q_start = (seq_len - batch_size) if (causal and q_start_pos is None) else (q_start_pos or 0)

    ir = MultiHeadLatentAttentionIR(
        q_nope=q_nope,
        q_rope=q_rope,
        c_kv_cache=c_kv,
        k_rope_cache=k_rope,
        w_uk=w_uk,
        w_uv=w_uv,
        causal=causal,
        q_start_pos=eff_q_start,
        page_table=perm,
    )
    comp = MLAStreamingCompiler(ddr7_cfg=m_cfg, chip_cfg=c_cfg)
    return comp.execute_mla_workload(ir, absorb_matrices=absorb_matrices, opt_level=opt_level, precision=precision)


def run_gqa_vs_mla_long_context_benchmark(
    seq_lengths: Sequence[int] = (64, 128, 256, 512),
    bw_gap: int = 6,
) -> List[Dict[str, object]]:
    """
    Apples-to-Apples Long-Context Decode (`Batch = 1`, `H_q = 8`, `D_qk = 24 [16 Content + 8 RoPE]`, `D_v = 24`,
    paired with `SwiGLU FFN 32x64x64`, 32-Layer Production TCO scale) comparing:
    - `GQA-4 (8Q:2KV, G=4) | BF16`     (`192 B/tok` KV, `Attn AI = 4.00 F/B`)
    - `GQA-4 (8Q:2KV, G=4) | FP8_E4M3` (`96 B/tok` KV,  `Attn AI = 8.00 F/B`)
    - `MLA Absorbed (Dc=16, Dr=8) | BF16`     (`48 B/tok` KV -> 4.0x compression, `Attn AI = 16.00 F/B`)
    - `MLA Absorbed (Dc=16, Dr=8) | FP8_E4M3` (`24 B/tok` KV -> 8.0x compression, `Attn AI = 32.00 F/B`)
    under realistic PCIe GDDR7 card memory bandwidth (`2048 / bw_gap` = `341 GB/s` at `bw_gap=6`).
    """
    from .energy_tco import LPUDDR7EnergyTCORooflineEvaluator

    base_ddr7 = DDR7Config()
    ddr7_cfg = dataclasses.replace(
        base_ddr7,
        t_ccd_s=bw_gap,
        t_ccd_l=max(base_ddr7.t_ccd_l, bw_gap + 2),
        ref_period=max(base_ddr7.ref_period, 400 + bw_gap * 30),
    )
    tco_eval = LPUDDR7EnergyTCORooflineEvaluator()

    # Pre-simulate the companion SwiGLU FFN sub-layer (`K=32, N=64, D=64`) in BF16 & FP8_E4M3 once
    ffn_cache: Dict[PrecisionMode, Tuple[Dict[str, object], LPUChipSimulator]] = {}
    for prec in (PrecisionMode.BF16, PrecisionMode.FP8_E4M3):
        fm, fchip, _ = run_swiglu_workload(
            batch_size=1, k_dim=32, n_dim=64, d_dim=64, opt_level=2, precision=prec, ddr7_cfg=ddr7_cfg
        )
        ffn_cache[prec] = (fm, fchip)

    ffn_flops = 2 * 1 * (2 * 32 * 64 + 64 * 64)  # 16,384 FLOPs
    rows: List[Dict[str, object]] = []

    for seq_len in seq_lengths:
        g_bf16, gc_bf16, _ = run_gqa_kv_workload(
            batch_size=1, num_q_heads=8, num_kv_heads=2, seq_len=seq_len, head_dim=24,
            opt_level=2, precision=PrecisionMode.BF16, ddr7_cfg=ddr7_cfg,
        )
        g_fp8, gc_fp8, _ = run_gqa_kv_workload(
            batch_size=1, num_q_heads=8, num_kv_heads=2, seq_len=seq_len, head_dim=24,
            opt_level=2, precision=PrecisionMode.FP8_E4M3, ddr7_cfg=ddr7_cfg,
        )
        m_bf16, mc_bf16, _ = run_mla_kv_workload(
            batch_size=1, num_q_heads=8, seq_len=seq_len, d_nope=16, d_rope=8, d_latent=16, d_v=24,
            absorb_matrices=True, opt_level=2, precision=PrecisionMode.BF16, ddr7_cfg=ddr7_cfg,
        )
        m_fp8, mc_fp8, _ = run_mla_kv_workload(
            batch_size=1, num_q_heads=8, seq_len=seq_len, d_nope=16, d_rope=8, d_latent=16, d_v=24,
            absorb_matrices=True, opt_level=2, precision=PrecisionMode.FP8_E4M3, ddr7_cfg=ddr7_cfg,
        )

        base_attn_cyc = int(g_bf16["cycles"])
        base_layer_cyc: Optional[int] = None

        candidates = [
            ("GQA-4 (8Q:2KV)       | BF16", "gqa", PrecisionMode.BF16, g_bf16, gc_bf16),
            ("GQA-4 (8Q:2KV)       | FP8_E4M3", "gqa", PrecisionMode.FP8_E4M3, g_fp8, gc_fp8),
            ("MLA Absorbed (Dc=16) | BF16", "mla", PrecisionMode.BF16, m_bf16, mc_bf16),
            ("MLA Absorbed (Dc=16) | FP8_E4M3", "mla", PrecisionMode.FP8_E4M3, m_fp8, mc_fp8),
        ]

        for label, kind, prec, am, achip in candidates:
            fm, fchip = ffn_cache[prec]
            attn_cyc = int(am["cycles"])
            ffn_cyc = int(fm["cycles"])
            layer_cyc = attn_cyc + ffn_cyc
            if base_layer_cyc is None:
                base_layer_cyc = layer_cyc

            kv_bytes = int(am["ddr7_bytes"])
            ffn_bytes = int(fm["ddr7_bytes"])
            layer_bytes = kv_bytes + ffn_bytes

            sem_attn_flops = 2 * 1 * 8 * seq_len * (24 + 24)
            exec_attn_flops = int(am["executed_flops"]) if kind == "mla" else sem_attn_flops
            semantic_layer_flops = sem_attn_flops + ffn_flops
            executed_layer_flops = exec_attn_flops + ffn_flops

            layer_sim_dict = {
                "tree_name": label,
                "k_tree": 1,
                "precision": prec.value,
                "step_cycles": layer_cyc,
                "total_flops": executed_layer_flops,
                "total_ddr7_bytes": layer_bytes,
                "ffn_arithmetic_intensity": ffn_flops / ffn_bytes,
                "layer_arithmetic_intensity": semantic_layer_flops / layer_bytes,
                "sram_vec_ops": achip.stats["mem0_ops"] + achip.stats["mem1_ops"] + fchip.stats["mem0_ops"] + fchip.stats["mem1_ops"],
                "stream_vec_hops": achip.stats["stream_hops"] + fchip.stats["stream_hops"],
                "vxm_ops": achip.stats["vxm_ops"] + fchip.stats["vxm_ops"],
                "sxm_ops": achip.stats["sxm_ops"] + fchip.stats["sxm_ops"],
            }
            tco_m = tco_eval.evaluate_decoding_mode(layer_sim_dict, expected_accepted_tokens=1.0)

            rows.append(
                {
                    "seq_len": seq_len,
                    "label": label,
                    "arch": kind,
                    "precision": prec.value,
                    "kv_ddr7_bytes": kv_bytes,
                    "kv_bytes_per_token": kv_bytes / seq_len,
                    "kv_sram_slots": int(am["kv_sram_slots"]),
                    "attn_semantic_ai": sem_attn_flops / kv_bytes,
                    "layer_ai": semantic_layer_flops / layer_bytes,
                    "attn_cycles": attn_cyc,
                    "ffn_cycles": ffn_cyc,
                    "layer_cycles": layer_cyc,
                    "attn_speedup_vs_gqa_bf16": base_attn_cyc / attn_cyc,
                    "layer_speedup_vs_gqa_bf16": base_layer_cyc / layer_cyc,
                    "cosine_sim": float(am["cosine_sim"]),
                    "energy_per_token_mj": float(tco_m["energy_per_token_mj"]),
                    "ddr7_energy_share_pct": float(tco_m["ddr7_energy_share_pct"]),
                    "total_tco_usd_per_1m_tokens": float(tco_m["total_tco_usd_per_1m_tokens"]),
                }
            )

    return rows


def run_context_parallel_decode_scaling_benchmark(
    seq_len: int = 1024,
    cp_degrees: Sequence[int] = (1, 2, 4, 8),
    bw_gap: int = 6,
    hop_latency: int = 12,
) -> List[Dict[str, object]]:
    """
    Compare Single-Card vs Multi-Card (`CP = 1, 2, 4, 8` LPUs) Ultra-Long-Context Decode (`Seq = 1024`)
    co-scheduling Paged Off-Chip DDR7 MLA (`FP8_E4M3`, Latent-Space C2C LSE Merge) vs GQA-4 (`BF16`, Output-Space C2C LSE Merge).
    """
    from ..compiler.context_parallel import ContextParallelMLACompiler
    from ..compiler.mla import MultiHeadLatentAttentionIR

    base_ddr7 = DDR7Config()
    ddr7_cfg = dataclasses.replace(
        base_ddr7,
        t_ccd_s=bw_gap,
        t_ccd_l=max(base_ddr7.t_ccd_l, bw_gap + 2),
        ref_period=max(base_ddr7.ref_period, 400 + bw_gap * 30),
    )
    c2c_cfg = C2CConfig(hop_latency=hop_latency)
    rng = np.random.default_rng(123)

    mla_ir = MultiHeadLatentAttentionIR(
        q_nope=rng.normal(0.0, 0.5, size=(1, 8, 16)),
        q_rope=rng.normal(0.0, 0.5, size=(1, 8, 8)),
        c_kv_cache=rng.normal(0.0, 0.4, size=(seq_len, 16)),
        k_rope_cache=rng.normal(0.0, 0.4, size=(seq_len, 8)),
        w_uk=rng.normal(0.0, 0.35, size=(8, 16, 16)),
        w_uv=rng.normal(0.0, 0.35, size=(8, 16, 24)),
    )
    gqa_ir = GroupedQueryAttentionIR(
        q=rng.normal(0.0, 0.5, size=(1, 8, 24)),
        k_cache=rng.normal(0.0, 0.4, size=(seq_len, 2, 24)),
        v_cache=rng.normal(0.0, 0.4, size=(seq_len, 2, 24)),
    )

    rows: List[Dict[str, object]] = []
    gqa_cp1_cyc: Optional[int] = None
    mla_cp1_cyc: Optional[int] = None

    for cp in cp_degrees:
        comp = ContextParallelMLACompiler(cp, ddr7_cfg=ddr7_cfg, c2c_cfg=c2c_cfg)
        gm, _, _ = comp.compile_and_run_cp_decode(gqa_ir=gqa_ir, partition="striped", precision=PrecisionMode.BF16)
        mm_bf16, _, _ = comp.compile_and_run_cp_decode(mla_ir=mla_ir, partition="striped", precision=PrecisionMode.BF16)
        mm_fp8, _, _ = comp.compile_and_run_cp_decode(mla_ir=mla_ir, partition="striped", precision=PrecisionMode.FP8_E4M3)

        gc = int(gm["cycles"])
        mc_bf = int(mm_bf16["cycles"])
        mc_fp = int(mm_fp8["cycles"])
        if gqa_cp1_cyc is None:
            gqa_cp1_cyc = gc
            mla_cp1_cyc = mc_fp

        rows.append(
            {
                "cp_degree": cp,
                "seq_len": seq_len,
                "tokens_per_chip": seq_len // cp,
                "gqa_bf16_cycles": gc,
                "mla_bf16_cycles": mc_bf,
                "mla_fp8_cycles": mc_fp,
                "gqa_self_speedup": gqa_cp1_cyc / gc,
                "mla_self_speedup": mla_cp1_cyc / mc_fp,
                "speedup_vs_gqa_cp1": gqa_cp1_cyc / mc_fp,
                "gqa_per_chip_ddr7_bytes": int(gm["per_chip_ddr7_bytes"]),
                "mla_per_chip_ddr7_bytes": int(mm_fp8["per_chip_ddr7_bytes"]),
                "gqa_c2c_bytes": int(gm["c2c_total_bytes"]),
                "mla_c2c_bytes": int(mm_fp8["c2c_total_bytes"]),
                "mla_fp8_cosine_sim": float(mm_fp8["cosine_sim"]),
            }
        )
    return rows


def run_context_parallel_causal_prefill_benchmark(
    seq_len: int = 256,
    cp_degree: int = 4,
    num_q_heads: int = 1,
    bw_gap: int = 6,
    hop_latency: int = 12,
) -> List[Dict[str, object]]:
    """
    Compare Single-Card Causal MLA Prefill (`CP=1`) vs Contiguous `Block-Ring` (`CP=4`)
    vs Causal Load-Balanced `Striped-Ring` (`CP=4`, `page p -> Rank p % CP`).
    """
    from ..compiler.context_parallel import ContextParallelMLACompiler
    from ..compiler.mla import MultiHeadLatentAttentionIR

    base_ddr7 = DDR7Config()
    ddr7_cfg = dataclasses.replace(
        base_ddr7,
        t_ccd_s=bw_gap,
        t_ccd_l=max(base_ddr7.t_ccd_l, bw_gap + 2),
        ref_period=max(base_ddr7.ref_period, 400 + bw_gap * 30),
    )
    c2c_cfg = C2CConfig(hop_latency=hop_latency)
    rng = np.random.default_rng(789)

    pref_ir = MultiHeadLatentAttentionIR(
        q_nope=rng.normal(0.0, 0.5, size=(seq_len, num_q_heads, 16)),
        q_rope=rng.normal(0.0, 0.5, size=(seq_len, num_q_heads, 8)),
        c_kv_cache=rng.normal(0.0, 0.4, size=(seq_len, 16)),
        k_rope_cache=rng.normal(0.0, 0.4, size=(seq_len, 8)),
        w_uk=rng.normal(0.0, 0.35, size=(num_q_heads, 16, 16)),
        w_uv=rng.normal(0.0, 0.35, size=(num_q_heads, 16, 24)),
        causal=True,
    )

    m_cp1, _, _ = ContextParallelMLACompiler(1, ddr7_cfg=ddr7_cfg, c2c_cfg=c2c_cfg).compile_and_run_cp_causal_prefill(
        pref_ir, partition_mode="block_ring", precision=PrecisionMode.BF16
    )
    m_blk, _, _ = ContextParallelMLACompiler(cp_degree, ddr7_cfg=ddr7_cfg, c2c_cfg=c2c_cfg).compile_and_run_cp_causal_prefill(
        pref_ir, partition_mode="block_ring", precision=PrecisionMode.BF16
    )
    m_str, _, _ = ContextParallelMLACompiler(cp_degree, ddr7_cfg=ddr7_cfg, c2c_cfg=c2c_cfg).compile_and_run_cp_causal_prefill(
        pref_ir, partition_mode="striped_ring", precision=PrecisionMode.BF16
    )

    c1 = int(m_cp1["cycles"])
    rows = []
    for label, m in [
        ("Single-Card Causal MLA (CP=1)", m_cp1),
        (f"Contiguous Block-Ring  (CP={cp_degree})", m_blk),
        (f"Striped Attention Ring (CP={cp_degree})", m_str),
    ]:
        rows.append(
            {
                **m,
                "label": label,
                "speedup_vs_cp1": c1 / int(m["cycles"]),
            }
        )
    return rows


def run_auto_parallel_4d_benchmark(
    tpot_sla_ms: float = 2.0,
) -> Dict[str, object]:
    """
    Execute the 4D Hybrid Parallelism (`TP × PP × CP × EP`) Auto-Compiler Searcher & Pareto-Optimal Planner
    on a 64-LPU 2-Rack Hierarchical Pod (`2 Racks × 4 Boards/Rack × 8 LPUs/Board = 64 Cards`, `32 GB GDDR7` per card,
    `Intra-Board = 8c`, `Intra-Rack = 28c`, `Inter-Rack Optical = 180c`) for `DeepSeek-MoE-320B-32K`,
    comparing canonical 1D/2D/3D baselines against the 3D Non-Dominated Pareto Frontier!
    """
    from ..compiler.auto_parallel_4d import (
        AutoParallel4DPlanner,
        ClusterHardwareTopology,
        LLMWorkloadSpec,
    )

    topo = ClusterHardwareTopology()
    workload = LLMWorkloadSpec()
    planner = AutoParallel4DPlanner(topology=topo)
    res = planner.search_optimal_4d_plans(workload, tpot_sla_ms=tpot_sla_ms)

    # Evaluate canonical non-optimal 1D/2D/3D baselines for side-by-side comparison
    b_oom = planner.evaluate_candidate(
        workload, tp=64, pp=1, cp=1, ep=4, attn_arch="gqa", precision="bf16", rail_striped_pp=False, speculative_tree_k=1
    )
    b_naive_tp = planner.evaluate_candidate(
        workload, tp=32, pp=2, cp=1, ep=1, attn_arch="mla", precision="fp8_e4m3", rail_striped_pp=False, speculative_tree_k=1
    )
    b_3d_gqa = planner.evaluate_candidate(
        workload, tp=8, pp=2, cp=4, ep=8, attn_arch="gqa", precision="fp8_e4m3", rail_striped_pp=False, speculative_tree_k=1
    )

    min_lat = res["min_latency_plan"]
    sla_rec = res["recommended_sla_plan"]
    min_tco = res["min_tco_plan"]

    def _to_row(role: str, c) -> Dict[str, object]:
        return {
            "role": role,
            "plan_id": c.plan_id,
            "feasible": c.feasible,
            "reject_reason": c.reject_reason,
            "ddr7_gb": c.total_ddr7_gb_per_card,
            "tpot_ms": c.tpot_latency_ms,
            "throughput_tok_s": c.cluster_throughput_tok_s,
            "energy_mj": c.energy_per_token_mj,
            "optical_kb": c.optical_bytes_per_step / 1024.0,
            "tco_usd": c.tco_usd_per_1m_tokens,
            "tp": c.tp,
            "pp": c.pp,
            "cp": c.cp,
            "ep": c.ep,
            "tp_moe": c.tp_moe,
        }

    comparison_rows = [
        _to_row("1. GQA-4 BF16 No-CP (OOM)", b_oom),
        _to_row("2. Naive Cross-Board TP (AR1)", b_naive_tp),
        _to_row("3. 3D GQA-4 FP8 (No Tree/RS)", b_3d_gqa),
        _to_row("4. Pareto Min-Latency 4D", min_lat),
        _to_row("5. Pareto Rack-Aligned SLA*", sla_rec),
        _to_row("6. Pareto Min-TCO/Max-Tput*", min_tco),
    ]

    return {
        "cluster_name": topo.name,
        "workload_name": workload.name,
        **res,
        "comparison_rows": comparison_rows,
    }
