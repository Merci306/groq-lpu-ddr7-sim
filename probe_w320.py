"""Feasibility probe: does the cycle sim survive tile_width=320 (real TSP lane count)?"""
import sys, time, dataclasses, tracemalloc
import numpy as np
from lpu_ddr7.config import ChipConfig, DDR7Config
from lpu_ddr7.profiler.trace import run_swiglu_workload
from lpu_ddr7.quantization import PrecisionMode

W = int(sys.argv[1]) if len(sys.argv) > 1 else 320
TILES = int(sys.argv[2]) if len(sys.argv) > 2 else 2
REF = sys.argv[3] if len(sys.argv) > 3 else "orig"

ddr = DDR7Config() if REF == "orig" else DDR7Config(ref_period=1900, t_refpb=86)
dim = W * TILES
t0 = time.perf_counter()
m, chip, prog = run_swiglu_workload(batch_size=1, k_dim=dim, n_dim=dim, d_dim=dim,
                                    precision=PrecisionMode.BF16,
                                    chip_cfg=ChipConfig(tile_width=W), ddr7_cfg=ddr)
dt = time.perf_counter() - t0
tiles = 3 * TILES * TILES
print(f"W={W} dim={dim} ref={REF} cycles={m['cycles']} tiles={tiles} cyc/tile={m['cycles']/tiles:.1f} "
      f"cos={m['cosine_sim']:.6f} ddr_bus%={m['ddr7_bus_pct']:.1f} mxm%={m['mxm_util_pct']:.1f} "
      f"wall={dt:.1f}s  us/cycle={1e6*dt/m['cycles']:.1f}")
