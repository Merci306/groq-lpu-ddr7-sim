"""Atomic per-slice micro-instructions for the 7-slot (6 on-chip + C2C) VLIW LPU architecture."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class StreamDir(Enum):
    EAST = 1   # Slice index increasing: 0 -> 1 -> 2 -> 3 -> 4 -> 5
    WEST = -1  # Slice index decreasing: 5 -> 4 -> 3 -> 2 -> 1 -> 0


@dataclass(frozen=True)
class DMAOp:
    """Slice 0: Issue deterministic off-chip DDR7 burst prefetch into an on-chip MEM0 slot."""

    tile_id: str
    dst_sram_slot: str


@dataclass(frozen=True)
class MEMOp:
    """Slice 1 (MEM0) / Slice 5 (MEM1): Direct-addressed SRAM read/write to/from a stream lane."""

    kind: str  # "READ" | "WRITE"
    slot: str
    row: int
    direction: StreamDir
    stream_id: int
    expected_tag: Optional[str] = None


@dataclass(frozen=True)
class SXMOp:
    """Slice 2 (SXM): Stream routing, 8×8 transpose, and zero-latency in-flight FP8/INT8 dequantization."""

    kind: str  # "ROUTE" | "DEQUANT_ROUTE" | "TRANSPOSE_LOAD" | "TRANSPOSE_EMIT"
    in_dir: Optional[StreamDir] = None
    in_stream: Optional[int] = None
    out_dir: Optional[StreamDir] = None
    out_stream: Optional[int] = None
    index: int = 0
    dequant_scale: float = 1.0


@dataclass(frozen=True)
class MXMOp:
    """Slice 3 (MXM): Weight installation (INSTALL_WEIGHT) or pipelined systolic GEMV (MATVEC)."""

    kind: str  # "INSTALL_WEIGHT" | "MATVEC"
    weight_bank: int  # 0 or 1
    in_dir: StreamDir
    in_stream: int
    row: int = 0
    out_dir: Optional[StreamDir] = None
    out_stream: Optional[int] = None


@dataclass(frozen=True)
class VXMOp:
    """Slice 4 (VXM): Vector ALU, INT8 dequant, SwiGLU Fwd/Bwd, and Causal/Tree-Masked Online Softmax."""

    kind: str
    vreg_dst: int
    in_dir: Optional[StreamDir] = None
    in_stream: Optional[int] = None
    clear: bool = False
    vreg_src2: int = 0
    out_dir: Optional[StreamDir] = None
    out_stream: Optional[int] = None
    row_idx: int = 0
    scale: float = 1.0
    causal: bool = False
    query_pos: int = 0
    kv_base_pos: int = 0
    dequant_scale: float = 1.0
    tree_bitmask: Optional[int] = None  # 8-bit speculative token tree ancestor visibility mask


@dataclass(frozen=True)
class C2COp:
    """Boundary Slice 6 (C2C): Deterministic Chip-to-Chip SerDes transceiver coupled to MEM0/MEM1."""

    kind: str  # "SEND" | "RECV_ACC" | "RECV_WRITE" | "SEND_PACK2_8BIT" | "RECV_UNPACK2_8BIT"
    slot: str
    row: int
    forward_mode: str = "none"  # "none" | "raw" | "accum"
    bank: str = "MEM1"          # "MEM0" | "MEM1"
    tag: Optional[str] = None
    dst_rank: Optional[int] = None
