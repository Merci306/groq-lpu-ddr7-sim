"""Tensor graph Intermediate Representation (IR) and reference NumPy execution."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SwiGLUGraphIR:
    """
    LLM SwiGLU Feed-Forward Network block IR:
      Gate   = X @ W_gate            (X: [B, K], W_gate: [K, N])
      Up     = X @ W_up              (W_up: [K, N])
      Hidden = SiLU(Gate) * Up       ([B, N])
      Out    = Hidden @ W_down_t^T   (W_down_t: [D, N] stored in PyTorch nn.Linear layout)
    """

    x: np.ndarray
    w_gate: np.ndarray
    w_up: np.ndarray
    w_down_t: np.ndarray


def numpy_swiglu_reference(ir: SwiGLUGraphIR) -> np.ndarray:
    """FP64 ground-truth NumPy computation for numerical equivalence checks."""
    gate = ir.x @ ir.w_gate
    up = ir.x @ ir.w_up
    silu_gate = gate / (1.0 + np.exp(-gate))
    hidden = silu_gate * up
    return hidden @ ir.w_down_t.T
