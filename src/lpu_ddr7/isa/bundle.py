"""Lockstep VLIW instruction bundle (6 on-chip slices + C2C transceiver slot) and assembly formatter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from .instructions import C2COp, DMAOp, MEMOp, MXMOp, SXMOp, VXMOp


@dataclass
class VLIWBundle:
    """Single-cycle lockstep VLIW instruction word (supports optional 7th C2C transceiver slot)."""

    dma: Optional[DMAOp] = None
    mem0: Optional[MEMOp] = None
    sxm: Optional[SXMOp] = None
    mxm: Optional[MXMOp] = None
    vxm: Optional[VXMOp] = None
    mem1: Optional[MEMOp] = None
    c2c: Optional[C2COp] = None

    def is_nop(self) -> bool:
        return not any((self.dma, self.mem0, self.sxm, self.mxm, self.vxm, self.mem1, self.c2c))

    def format_asm(self, cycle: int) -> str:
        parts = []
        if self.dma:
            parts.append(f"DMA:PREFETCH({self.dma.tile_id}->{self.dma.dst_sram_slot})")
        if self.mem0:
            parts.append(
                f"MEM0:{self.mem0.kind}({self.mem0.slot}[{self.mem0.row}], "
                f"{self.mem0.direction.name[0]}{self.mem0.stream_id})"
            )
        if self.sxm:
            dq = ",dq" if self.sxm.dequant_scale != 1.0 else ""
            if self.sxm.kind == "TRANSPOSE_LOAD":
                parts.append(f"SXM:T_LOAD(r{self.sxm.index}<-{self.sxm.in_dir.name[0]}{self.sxm.in_stream})")
            elif self.sxm.kind == "TRANSPOSE_EMIT":
                parts.append(f"SXM:T_EMIT(c{self.sxm.index}{dq}->{self.sxm.out_dir.name[0]}{self.sxm.out_stream})")
            elif self.sxm.kind == "DEQUANT_ROUTE":
                parts.append(
                    f"SXM:DQ_ROUTE({self.sxm.in_dir.name[0]}{self.sxm.in_stream}->"
                    f"{self.sxm.out_dir.name[0]}{self.sxm.out_stream})"
                )
            else:
                parts.append("SXM:ROUTE")
        if self.mxm:
            if self.mxm.kind == "INSTALL_WEIGHT":
                parts.append(
                    f"MXM:IW(B{self.mxm.weight_bank}[{self.mxm.row}]<-"
                    f"{self.mxm.in_dir.name[0]}{self.mxm.in_stream})"
                )
            else:
                parts.append(
                    f"MXM:GEMV(B{self.mxm.weight_bank}, "
                    f"{self.mxm.in_dir.name[0]}{self.mxm.in_stream}->"
                    f"{self.mxm.out_dir.name[0]}{self.mxm.out_stream})"
                )
        if self.vxm:
            if self.vxm.kind == "ACC":
                emit = f"->{self.vxm.out_dir.name[0]}{self.vxm.out_stream}" if self.vxm.out_dir else ""
                dq = ",dq" if self.vxm.dequant_scale != 1.0 else ""
                mode = "SET" if self.vxm.clear else "ADD"
                parts.append(f"VXM:{mode}(V{self.vxm.vreg_dst}{dq}<-{self.vxm.in_dir.name[0]}{self.vxm.in_stream}{emit})")
            elif self.vxm.kind == "SILU_MUL_EMIT":
                parts.append(
                    f"VXM:SILU_MUL(V{self.vxm.vreg_dst},V{self.vxm.vreg_src2}->"
                    f"{self.vxm.out_dir.name[0]}{self.vxm.out_stream})"
                )
            elif self.vxm.kind == "LOAD_VREG":
                parts.append(f"VXM:LOAD(V{self.vxm.vreg_dst}<-{self.vxm.in_dir.name[0]}{self.vxm.in_stream})")
            elif self.vxm.kind in ("SWIGLU_BWD_DU_EMIT", "SWIGLU_BWD_DG_EMIT"):
                parts.append(
                    f"VXM:{self.vxm.kind}(V{self.vxm.vreg_dst},V{self.vxm.vreg_src2}->"
                    f"{self.vxm.out_dir.name[0]}{self.vxm.out_stream})"
                )
            elif self.vxm.kind == "ONLINE_SOFTMAX":
                parts.append(
                    f"VXM:OSOFTMAX(V{self.vxm.vreg_dst},r{self.vxm.row_idx}->"
                    f"{self.vxm.out_dir.name[0]}{self.vxm.out_stream})"
                )
            elif self.vxm.kind == "ONLINE_ACC":
                parts.append(
                    f"VXM:OACC(V{self.vxm.vreg_dst},r{self.vxm.row_idx}<-"
                    f"{self.vxm.in_dir.name[0]}{self.vxm.in_stream})"
                )
            elif self.vxm.kind == "ONLINE_NORM_EMIT":
                parts.append(
                    f"VXM:ONORM(V{self.vxm.vreg_dst},r{self.vxm.row_idx}->"
                    f"{self.vxm.out_dir.name[0]}{self.vxm.out_stream})"
                )
        if self.mem1:
            parts.append(
                f"MEM1:{self.mem1.kind}({self.mem1.slot}[{self.mem1.row}], "
                f"{self.mem1.direction.name[0]}{self.mem1.stream_id})"
            )
        if self.c2c:
            fwd = f",fwd={self.c2c.forward_mode}" if self.c2c.forward_mode != "none" else ""
            dst = f",dst={self.c2c.dst_rank}" if self.c2c.dst_rank is not None else ""
            bnk = f"{self.c2c.bank}:" if self.c2c.bank != "MEM1" else ""
            parts.append(f"C2C:{self.c2c.kind}({bnk}{self.c2c.slot}[{self.c2c.row}]{fwd}{dst})")
        body = " | ".join(parts) if parts else "NOP"
        return f"C{cycle:04d} :: {body}"


def format_program_asm(program: Iterable[VLIWBundle], skip_nop: bool = False) -> str:
    """Render an entire VLIW program into human-readable `.lpu.asm` text."""
    lines = ["# Groq-Style LPU + Tier-2 DDR7 + C2C 7-Slot Lockstep VLIW Assembly"]
    for cycle, bundle in enumerate(program):
        if skip_nop and bundle.is_nop():
            continue
        lines.append(bundle.format_asm(cycle))
    return "\n".join(lines) + "\n"
