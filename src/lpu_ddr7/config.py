"""Hardware topology, Hierarchical C2C deterministic link, and JEDEC GDDR7/DDR7 timing configurations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

SLICE_DMA = 0
SLICE_MEM0 = 1
SLICE_SXM = 2
SLICE_MXM = 3
SLICE_VXM = 4
SLICE_MEM1 = 5
SLICE_C2C = 6

SLICE_NAMES = {
    SLICE_DMA: "DMA ",
    SLICE_MEM0: "MEM0",
    SLICE_SXM: "SXM ",
    SLICE_MXM: "MXM ",
    SLICE_VXM: "VXM ",
    SLICE_MEM1: "MEM1",
    SLICE_C2C: "C2C ",
}


@dataclass(frozen=True)
class ChipConfig:
    """Spatial LPU core topology parameters."""

    tile_width: int = 8       # SIMD lane width W and MXM W×W array dimension
    num_slices: int = 6       # On-chip spatial stream slices: 0:DMA..5:MEM1 (C2C sits at East boundary)
    num_streams: int = 8      # Physical stream lanes per direction (EAST / WEST)
    mxm_latency: int = 3      # Fixed MXM systolic dot-product pipeline stages
    num_vregs: int = 128      # Vector accumulator registers inside VXM


@dataclass(frozen=True)
class C2CConfig:
    """
    Groq-style plesiochronous deterministic Chip-to-Chip (C2C) SerDes configuration.
    Supports both flat homogeneous rings and 2-tier hierarchical multi-rack pods:
    - Intra-board / intra-chassis links (`src // intra_group_size == dst // intra_group_size`): `hop_latency` cycles;
    - Inter-rack / cross-chassis optical links (`src // intra_group_size != dst // intra_group_size`):
      `inter_hop_latency` cycles (defaults to `hop_latency` when `None`).
    """

    hop_latency: int = 12                     # Intra-board C2C hop latency in 1 GHz LPU cycles
    elem_bytes: int = 2                       # Logical BF16 payload bytes per element transferred across C2C
    intra_group_size: Optional[int] = None    # Chips per low-latency board/node island (e.g. 2 or 4)
    inter_hop_latency: Optional[int] = None   # Cross-rack optical C2C hop latency in 1 GHz cycles (e.g. 160)
    # Link serialization: cycles one W-element flit occupies a directed link (1 = legacy "one vector per cycle").
    # At W=320 BF16 a flit is 640 B; a 12.2 GB/s Groq link @0.9 GHz moves ~13.6 B/cycle -> ~48 cycles/flit.
    flit_cycles: int = 1

    def eff_latency(self, src_rank: int, dst_rank: int) -> int:
        """Cycle distance from SEND issue to RECV (store-and-forward: last byte lands after serialization)."""
        return self.link_latency(src_rank, dst_rank) + max(1, self.flit_cycles) - 1

    def is_inter_group_link(self, src_rank: int, dst_rank: int) -> bool:
        if self.intra_group_size is None or self.intra_group_size <= 0:
            return False
        return (src_rank // self.intra_group_size) != (dst_rank // self.intra_group_size)

    def link_latency(self, src_rank: int, dst_rank: int) -> int:
        if self.inter_hop_latency is not None and self.is_inter_group_link(src_rank, dst_rank):
            return self.inter_hop_latency
        return self.hop_latency


@dataclass(frozen=True)
class DDR7Config:
    """
    Cycle-level off-chip GDDR7 / next-gen DDR7 timing configuration (referenced to 1 GHz LPU clock).
    """

    num_channels: int = 4
    subchannels_per_ch: int = 4
    bank_groups: int = 4
    banks_per_bg: int = 4

    t_rcd: int = 12
    t_cl: int = 14
    t_rp: int = 12
    t_ccd_s: int = 1
    t_ccd_l: int = 4
    t_rc: int = 38
    t_phy: int = 4

    ref_period: int = 400
    t_refpb: int = 18

    def is_bank_refreshing(self, cycle: int, bank_id: int) -> bool:
        """Deterministic staggered per-bank refresh schedule."""
        phase_offset = (bank_id * 29) % self.ref_period
        rel = (cycle - phase_offset) % self.ref_period
        return 0 <= rel < self.t_refpb
