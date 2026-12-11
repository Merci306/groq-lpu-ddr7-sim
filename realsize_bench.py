"""
Real-layer-size cycle-level runs of the LPU+DDR7 simulator.

Hardware scaled to a real Groq TSP / GroqCard:
  * tile_width W = 320 lanes: one 320x320 MXM = 320*320*2 FLOP/cycle = 184 TFLOPS @0.9 GHz
    (GroqCard datasheet: 188 TFLOPS FP16 @900 MHz). One W-row/cycle of BF16 weights = 640 B/cycle
    = 576 GB/s @0.9 GHz (a 256-bit GDDR7 bus @18 Gbps; the 4D planner assumes 512 GB/s).
  * DDR refresh: ref_period 400 -> 1800 cycles (Micron TN-ED-03: GDDR6 tREFI = 2 us @0.9 GHz),
    t_refpb scaled 18 -> 81 to keep the original 4.5% duty. (With the original 400-cycle period a
    320-row tile burst can never avoid a refresh window and the DMA scheduler spins forever.)
  * C2C: hop 217 cycles (ISCA'22 Table 2, intra-node, 900 MHz cycles) / 650 cycles (722 ns global hop);
    serialization flit_cycles = ceil(640 B / (12.2 GB/s / 0.9 GHz)) = 48 for one link,
    7 if a flit is striped over all 7 local links of an 8-chip node (upper bound).

Workload: planner's DeepSeek-MoE-320B-32K dense part, d_model = 5120, shared-FFN 4096 padded to 5120
(16 tiles) so each TP=8 rank holds 2 full 320-lane tiles (a 320-lane machine pays this 25% padding).
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from lpu_ddr7.config import C2CConfig, ChipConfig, DDR7Config
from lpu_ddr7.hardware.chip import LPUChipSimulator
from lpu_ddr7.hardware.cluster import LPUClusterSimulator
from lpu_ddr7.compiler.pipeline_parallel import (
    MultiLayerTensorParallelCompiler,
    PipelineParallelCompiler,
    numpy_multilayer_forward_reference,
)
from lpu_ddr7.profiler.trace import _build_multilayer_ir, run_tp_swiglu_workload
from lpu_ddr7.quantization import PrecisionMode, compute_quant_error_metrics


# ---------------------------------------------------------------- lean tracing (memory) shim
class _NullList(list):
    def append(self, x):  # cycle_events: never read by the benchmarks
        pass


class _LastRow(list):
    """gantt_trace replacement: keeps only the last row (cluster writes gantt_trace[-1]['C2C']) + a count."""

    def __init__(self):
        super().__init__()
        self._n = 0

    def append(self, x):
        if list.__len__(self):
            list.__setitem__(self, 0, x)
        else:
            list.append(self, x)
        self._n += 1

    def clear(self):
        list.clear(self)
        self._n = 0

    def __len__(self):
        return self._n


_orig_chip_init = LPUChipSimulator.__init__


def _lean_chip_init(self, *a, **k):
    _orig_chip_init(self, *a, **k)
    self.gantt_trace = _LastRow()
    self.cycle_events = _NullList()


LPUChipSimulator.__init__ = _lean_chip_init

# ---------------------------------------------------------------- configs
W = 320
# num_vregs 128 -> 1024 so batch up to 320 can keep GATE/UP/DOWN accumulators apart
# (equivalent to accumulating partial sums in SRAM at no extra cost; timing unaffected).
CHIP = ChipConfig(tile_width=W, num_vregs=1024)
DDR = DDR7Config(ref_period=1800, t_refpb=81)
CLOCK_GHZ = 0.9
D_MODEL = 5120
N_FFN = 5120  # 4096 padded to 16 x 320 lanes
LINK_GBS = 12.2
FLIT_1 = int(np.ceil(W * 2 / (LINK_GBS / CLOCK_GHZ)))  # 48
FLIT_7 = int(np.ceil(W * 2 / (7 * LINK_GBS / CLOCK_GHZ)))  # 7

LINKS = {
    "orig": dict(hop_latency=12, flit_cycles=1),        # original simulator link, scaled to W=320
    "real1": dict(hop_latency=217, flit_cycles=FLIT_1),  # ISCA'22 intra-node hop, 1 link
    "real7": dict(hop_latency=217, flit_cycles=FLIT_7),  # same, striped over 7 local links
    "glob1": dict(hop_latency=650, flit_cycles=FLIT_1),  # 722 ns global hop, 1 link
}


def link_cfg(name: str) -> C2CConfig:
    return C2CConfig(elem_bytes=2, **LINKS[name])


def _peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


# ---------------------------------------------------------------- A: single-layer TP SwiGLU
def job_tp_layer(batch: int, tp: int, link: str, mode: str) -> dict:
    t0 = time.perf_counter()
    m, cluster, _ = run_tp_swiglu_workload(
        tp_degree=tp, batch_size=batch, k_dim=D_MODEL, n_dim=N_FFN, d_dim=D_MODEL,
        opt_level=2, allreduce_mode=mode, precision=PrecisionMode.BF16,
        chip_cfg=CHIP, ddr7_cfg=DDR, c2c_cfg=link_cfg(link),
    )
    out = {k: m[k] for k in ("tp_degree", "batch", "allreduce_mode", "cycles", "local_compute_cycles",
                             "exposed_c2c_cycles", "exposed_c2c_pct", "per_chip_ddr7_bytes",
                             "per_link_c2c_bytes", "total_c2c_packets", "avg_mxm_util_pct", "cosine_sim")}
    out.update(section="A", link=link, wall_s=time.perf_counter() - t0, peak_rss_gb=_peak_rss_gb())
    return out


# ---------------------------------------------------------------- B: TP=4 vs PP=4 on a 4-layer stack
def job_tp_vs_pp(kind: str, m_count: int, link: str, num_chips: int = 4, num_layers: int = 4) -> dict:
    t0 = time.perf_counter()
    ir = _build_multilayer_ir(num_layers, m_count, 1, D_MODEL, N_FFN, with_grads=False, seed=2027)
    ref = numpy_multilayer_forward_reference(ir)
    lc = link_cfg(link)
    cl = LPUClusterSimulator(num_chips, ddr7_cfg=DDR, chip_cfg=CHIP, c2c_cfg=lc)
    if kind == "tp":
        comp = MultiLayerTensorParallelCompiler(num_chips, ddr7_cfg=DDR, chip_cfg=CHIP, c2c_cfg=lc)
        progs, info = comp.compile_and_prepare(ir, cl, precision=PrecisionMode.BF16)
        out_chip = 0
    else:
        comp = PipelineParallelCompiler(num_chips, ddr7_cfg=DDR, chip_cfg=CHIP, c2c_cfg=lc)
        progs, info = comp.compile_and_prepare(ir, cl, schedule_mode="inference_microbatch",
                                               precision=PrecisionMode.BF16)
        out_chip = num_chips - 1
    t_comp = time.perf_counter() - t0
    cl.run_per_rank_programs(progs)
    d_tiles = D_MODEL // W
    y = np.concatenate(
        [cl.chips[out_chip].read_sram_slot("MEM1", f"FINAL_OUT_MB{m_count-1}_{i}")[:1, :] for i in range(d_tiles)],
        axis=1,
    )
    cos = compute_quant_error_metrics(y, ref[-1])["cosine_sim"]
    if cos < 0.995:
        raise AssertionError(f"{kind} M={m_count} link={link}: cos={cos}")
    return dict(
        section="B", kind=kind, M=m_count, link=link,
        total_cycles=int(info["total_cycles"]),
        first_mb_latency_cycles=int(info["first_microbatch_latency_cycles"]),
        c2c_bytes=cl.c2c_ring.total_bytes_transferred,
        cosine_sim=cos, compile_s=t_comp, wall_s=time.perf_counter() - t0, peak_rss_gb=_peak_rss_gb(),
    )


# ---------------------------------------------------------------- driver
def jobs_A(batches=(1, 32, 320)):
    js = []
    for b in batches:
        js.append(("A", (b, 1, "orig", "ring_stream_overlap")))
        modes = ("ring_rs_ag",) if b == 320 else ("ring_stream_overlap", "ring_rs_ag")
        for tp in (2, 4, 8):
            for link in ("orig", "real1", "real7"):
                for mode in modes:
                    js.append(("A", (b, tp, link, mode)))
    return js


def jobs_B():
    return [("B", (kind, m, link)) for link in ("orig", "real1", "glob1") for m in (1, 8) for kind in ("tp", "pp")]


def _run(job):
    sec, args = job
    try:
        return job_tp_layer(*args) if sec == "A" else job_tp_vs_pp(*args)
    except Exception as e:  # keep the sweep going; report the failure
        return dict(section=sec, args=list(args), error=f"{type(e).__name__}: {e}")


def main():
    which = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    out_path = sys.argv[3] if len(sys.argv) > 3 else f"outputs/realsize_{which}.jsonl"
    if which == "pilot":
        jobs = [("A", (1, 8, "real1", "ring_stream_overlap"))]
    elif which == "A":
        jobs = jobs_A()
    elif which == "A2":  # rerun of batch 32 / 320 after the vreg-aliasing fix
        jobs = jobs_A((32, 320))
    elif which == "B":
        jobs = jobs_B()
    else:
        raise SystemExit(f"unknown section {which}")
    # biggest jobs first so the pool tail is short
    jobs.sort(key=lambda j: -(j[1][0] if j[0] == "A" else (100 * j[1][1])))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    print(f"W={W} FLIT_1={FLIT_1} FLIT_7={FLIT_7} jobs={len(jobs)} workers={workers}", flush=True)
    with open(out_path, "a") as f, ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run, j): j for j in jobs}
        for fu in as_completed(futs):
            r = fu.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
