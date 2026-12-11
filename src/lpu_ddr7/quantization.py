"""Bit-accurate BF16, OCP FP8 (E4M3FN), and symmetric INT8 tile quantization codecs and error metrics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict
import numpy as np


class PrecisionMode(Enum):
    """Off-chip DDR7 storage & transfer precision modes."""

    FP64 = "fp64"          # Exact double-precision verification baseline (modeled at 2 B/elem bus width)
    BF16 = "bf16"          # IEEE-754 BFloat16 (1-8-7), 2 Bytes/elem
    FP8_E4M3 = "fp8_e4m3"  # OCP FP8 E4M3FN (1-4-3, bias=7, max=448.0) + per-tile scale, 1 Byte/elem
    INT8 = "int8"          # Symmetric signed INT8 [-127, 127] + per-tile scale, 1 Byte/elem

    @property
    def bytes_per_elem(self) -> int:
        return 1 if self in (PrecisionMode.FP8_E4M3, PrecisionMode.INT8) else 2

    @property
    def rows_per_ddr7_burst(self) -> int:
        """Number of 8-element rows packed into a single 16-byte DDR7 sub-channel burst."""
        return 2 if self.bytes_per_elem == 1 else 1


@dataclass(frozen=True)
class QuantizedTilePayload:
    """
    Represents a tile stored in off-chip DDR7:
    - `q_grid`: Raw unscaled quantized values transferred into on-chip MEM0 (e.g., integers in [-127, 127]
      for INT8 or exact E4M3 grid values in [-448, 448] for FP8_E4M3). Must be multiplied by `dequant_scale`
      on-the-fly in SXM/VXM to recover true floating-point magnitude!
    - `dequant_scale`: Per-tile scale factor latched into SXM/VXM online dequantization registers.
    """

    q_grid: np.ndarray
    dequant_scale: float
    precision: PrecisionMode

    @property
    def bytes_per_elem(self) -> int:
        return self.precision.bytes_per_elem


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    """Construct all 127 non-NaN non-negative OCP FP8 E4M3FN representable magnitudes (max = 448.0)."""
    vals = []
    bias = 7
    for exp_bits in range(16):
        for mant_bits in range(8):
            if exp_bits == 15 and mant_bits == 7:
                continue  # 0x7F / 0xFF is NaN in OCP E4M3FN
            if exp_bits == 0:
                val = (mant_bits / 8.0) * (2.0 ** (1 - bias))
            else:
                val = (1.0 + mant_bits / 8.0) * (2.0 ** (exp_bits - bias))
            vals.append(val)
    return np.array(sorted(vals), dtype=np.float64)


_FP8_E4M3_POS_LUT = _build_fp8_e4m3fn_lut()
_FP8_E4M3_MAX = 448.0


def _round_to_bf16(x: np.ndarray) -> np.ndarray:
    """Bit-exact round-to-nearest-even FP32 -> BF16 truncation."""
    f32 = x.astype(np.float32)
    bits = f32.view(np.uint32)
    lsb = (bits >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    bf16_bits = (bits + rounding_bias) & np.uint32(0xFFFF0000)
    return bf16_bits.view(np.float32).astype(np.float64)


def _snap_to_fp8_e4m3_grid(scaled: np.ndarray) -> np.ndarray:
    """Snap scaled tensor values in [-448, 448] to nearest representable OCP FP8 E4M3FN levels."""
    clipped = np.clip(scaled, -_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    signs = np.sign(clipped)
    mags = np.abs(clipped)
    idx = np.searchsorted(_FP8_E4M3_POS_LUT, mags)
    idx_hi = np.clip(idx, 0, len(_FP8_E4M3_POS_LUT) - 1)
    idx_lo = np.clip(idx - 1, 0, len(_FP8_E4M3_POS_LUT) - 1)
    v_hi = _FP8_E4M3_POS_LUT[idx_hi]
    v_lo = _FP8_E4M3_POS_LUT[idx_lo]
    choose_hi = np.abs(mags - v_hi) < np.abs(mags - v_lo)
    snapped = np.where(choose_hi, v_hi, v_lo)
    return signs * snapped


def quantize_tile(matrix: np.ndarray, precision: PrecisionMode) -> QuantizedTilePayload:
    """Quantize a W×W floating-point tile for off-chip DDR7 storage."""
    mat = matrix.astype(np.float64)
    if precision == PrecisionMode.FP64:
        return QuantizedTilePayload(q_grid=mat.copy(), dequant_scale=1.0, precision=precision)

    if precision == PrecisionMode.BF16:
        return QuantizedTilePayload(q_grid=_round_to_bf16(mat), dequant_scale=1.0, precision=precision)

    amax = float(np.max(np.abs(mat)))
    if precision == PrecisionMode.FP8_E4M3:
        scale = (amax / _FP8_E4M3_MAX) if amax > 0.0 else 1.0
        q_grid = _snap_to_fp8_e4m3_grid(mat / scale)
        return QuantizedTilePayload(q_grid=q_grid, dequant_scale=scale, precision=precision)

    if precision == PrecisionMode.INT8:
        scale = (amax / 127.0) if amax > 0.0 else 1.0
        q_grid = np.clip(np.round(mat / scale), -127.0, 127.0)
        return QuantizedTilePayload(q_grid=q_grid, dequant_scale=scale, precision=precision)

    raise ValueError(f"Unsupported PrecisionMode: {precision}")


def compute_quant_error_metrics(sim_out: np.ndarray, ref_out: np.ndarray) -> Dict[str, float]:
    """Compute max absolute error, RMSE, Cosine Similarity, and SQNR (dB) against FP64 reference."""
    diff = sim_out - ref_out
    max_abs = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    denom = float(np.linalg.norm(sim_out) * np.linalg.norm(ref_out))
    cos_sim = float(np.sum(sim_out * ref_out) / denom) if denom > 0.0 else 1.0
    sig_pow = float(np.sum(ref_out ** 2))
    noise_pow = float(np.sum(diff ** 2))
    sqnr_db = float(10.0 * np.log10(sig_pow / noise_pow)) if noise_pow > 1e-30 else 300.0
    return {
        "max_err": max_abs,
        "rmse": rmse,
        "cosine_sim": cos_sim,
        "sqnr_db": sqnr_db,
    }
