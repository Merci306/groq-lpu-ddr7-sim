"""Top-level cycle-accurate lockstep LPU + Tier-2 DDR7 chip simulator."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from ..config import ChipConfig, SLICE_MEM0, SLICE_MEM1, SLICE_MXM, SLICE_SXM, SLICE_VXM
from ..errors import DeterministicHazardError, SRAMTagHazardError
from ..isa.bundle import VLIWBundle
from ..isa.instructions import StreamDir
from .ddr7 import DDR7MemorySubsystem
from .functional_units import MXMUnit, SXMUnit, VXMUnit
from .sram import OnChipSRAMBank
from .stream_fabric import StreamFabric


class LPUChipSimulator:
    """Lockstep VLIW clock-driven spatial LPU simulator paired with off-chip DDR7."""

    def __init__(self, ddr7: DDR7MemorySubsystem, chip_cfg: Optional[ChipConfig] = None):
        self.cfg = chip_cfg or ChipConfig()
        self.ddr7 = ddr7
        self.cycle: int = 0

        self.mem0 = OnChipSRAMBank("MEM0", self.cfg.tile_width)
        self.mem1 = OnChipSRAMBank("MEM1", self.cfg.tile_width)
        self.fabric = StreamFabric(self.cfg.num_slices, self.cfg.num_streams)
        self.sxm = SXMUnit(self.cfg.tile_width)
        self.mxm = MXMUnit(self.cfg.tile_width, self.cfg.mxm_latency)
        self.vxm = VXMUnit(self.cfg.tile_width, self.cfg.num_vregs)

        self.pending_dma_writes: Dict[int, List[Tuple[str, int, np.ndarray, str]]] = {}
        self.last_dma_written_cells: Set[Tuple[str, int]] = set()
        self.stats: Dict[str, int] = {
            "dma_issues": 0,
            "mem0_ops": 0,
            "sxm_ops": 0,
            "mxm_matvecs": 0,
            "mxm_weight_loads": 0,
            "vxm_ops": 0,
            "mem1_ops": 0,
            "stream_hops": 0,
        }
        self.gantt_trace: List[Dict[str, str]] = []
        self.cycle_events: List[Tuple[int, str, str]] = []

    def allocate_sram_slot(
        self, bank: str, slot_name: str, init_data: Optional[np.ndarray] = None, tag: Optional[str] = None
    ) -> None:
        target = self.mem0 if bank == "MEM0" else self.mem1
        target.allocate_slot(slot_name, init_data=init_data, tag=tag)

    def read_sram_slot(self, bank: str, slot_name: str) -> np.ndarray:
        target = self.mem0 if bank == "MEM0" else self.mem1
        return target.read_slot_matrix(slot_name)

    def run_program(self, program: List[VLIWBundle]) -> None:
        self.cycle = 0
        self.ddr7.reset_timing_state()
        self.fabric.reset()
        self.mxm.reset_pipeline()
        self.pending_dma_writes.clear()
        self.last_dma_written_cells.clear()
        self.gantt_trace.clear()
        self.cycle_events.clear()
        for k in self.stats:
            self.stats[k] = 0

        for c, bundle in enumerate(program):
            self.cycle = c
            self._step_cycle(bundle)

        self.stats["stream_hops"] = self.fabric.total_hops
        self.fabric.assert_drained()
        self.mxm.assert_drained()
        if self.pending_dma_writes:
            raise DeterministicHazardError("Program terminated with in-flight DDR7 DMA bursts remaining")

    def _step_cycle(self, bundle: VLIWBundle) -> None:
        c = self.cycle
        trace_row = {name: "." for name in ("DMA", "MEM0", "SXM", "MXM", "VXM", "MEM1", "C2C")}

        dma_written_cells: Set[Tuple[str, int]] = set()
        if c in self.pending_dma_writes:
            for slot, r, vec, tid in self.pending_dma_writes.pop(c):
                self.mem0.dma_write_row(c, slot, r, vec, tid)
                dma_written_cells.add((slot, r))
                self.cycle_events.append((c, "DMA_WRITEBACK", f"{tid}[{r}]->{slot}[{r}]"))
            trace_row["DMA"] = "W"
        self.last_dma_written_cells = dma_written_cells

        mem0_inject: Optional[Tuple[StreamDir, int, np.ndarray]] = None
        mem1_inject: Optional[Tuple[StreamDir, int, np.ndarray]] = None
        sxm_inject: Optional[Tuple[StreamDir, int, np.ndarray]] = None
        vxm_inject: Optional[Tuple[StreamDir, int, np.ndarray]] = None

        if bundle.dma is not None:
            op = bundle.dma
            self.stats["dma_issues"] += 1
            trace_row["DMA"] = "I" if trace_row["DMA"] == "." else "B"
            if not self.mem0.has_slot(op.dst_sram_slot):
                self.mem0.allocate_slot(op.dst_sram_slot)
            arrivals, mat = self.ddr7.compute_and_validate_burst(c, op.tile_id, check_hardware_state=True)
            for r_idx, arr_c in enumerate(arrivals):
                self.pending_dma_writes.setdefault(arr_c, []).append(
                    (op.dst_sram_slot, r_idx, mat[r_idx, :].copy(), op.tile_id)
                )
            self.cycle_events.append((c, "DMA_ISSUE", f"PREFETCH {op.tile_id}->{op.dst_sram_slot}"))

        if bundle.mem0 is not None:
            op = bundle.mem0
            self.stats["mem0_ops"] += 1
            if op.kind == "READ":
                trace_row["MEM0"] = "R"
                vec = self.mem0.stream_read_row(c, op.slot, op.row, expected_tag=op.expected_tag)
                mem0_inject = (op.direction, op.stream_id, vec)
                self.cycle_events.append((c, "MEM0", f"READ {op.slot}[{op.row}]"))
            elif op.kind == "WRITE":
                trace_row["MEM0"] = "W"
                if (op.slot, op.row) in dma_written_cells:
                    raise SRAMTagHazardError(f"[Cycle {c}] MEM0 write port collided with DMA writeback")
                vec = self.fabric.consume(c, op.direction, op.stream_id, SLICE_MEM0)
                self.mem0.stream_write_row(c, op.slot, op.row, vec, tag=op.expected_tag)
                self.cycle_events.append((c, "MEM0", f"WRITE {op.slot}[{op.row}]"))

        if bundle.sxm is not None:
            self.stats["sxm_ops"] += 1
            sym, sxm_inject = self.sxm.execute(c, bundle.sxm, self.fabric)
            trace_row["SXM"] = sym
            self.cycle_events.append((c, "SXM", f"{bundle.sxm.kind}[{bundle.sxm.index}]"))

        if bundle.mxm is not None:
            sym = self.mxm.execute(c, bundle.mxm, self.fabric)
            trace_row["MXM"] = sym
            if sym == "L":
                self.stats["mxm_weight_loads"] += 1
            else:
                self.stats["mxm_matvecs"] += 1
            self.cycle_events.append((c, "MXM", f"{bundle.mxm.kind}(B{bundle.mxm.weight_bank})"))

        if bundle.vxm is not None:
            self.stats["vxm_ops"] += 1
            sym, vxm_inject = self.vxm.execute(c, bundle.vxm, self.fabric)
            trace_row["VXM"] = sym
            self.cycle_events.append((c, "VXM", f"{bundle.vxm.kind}(V{bundle.vxm.vreg_dst})"))

        if bundle.mem1 is not None:
            op = bundle.mem1
            self.stats["mem1_ops"] += 1
            if op.kind == "READ":
                trace_row["MEM1"] = "R"
                vec = self.mem1.stream_read_row(c, op.slot, op.row, expected_tag=op.expected_tag)
                mem1_inject = (op.direction, op.stream_id, vec)
                self.cycle_events.append((c, "MEM1", f"READ {op.slot}[{op.row}]"))
            elif op.kind == "WRITE":
                trace_row["MEM1"] = "W"
                if not self.mem1.has_slot(op.slot):
                    self.mem1.allocate_slot(op.slot)
                vec = self.fabric.consume(c, op.direction, op.stream_id, SLICE_MEM1)
                self.mem1.stream_write_row(c, op.slot, op.row, vec, tag=op.expected_tag)
                self.cycle_events.append((c, "MEM1", f"WRITE {op.slot}[{op.row}]"))

        self.fabric.begin_injection_phase()
        if mem0_inject is not None:
            self.fabric.inject(c, mem0_inject[0], mem0_inject[1], SLICE_MEM0, mem0_inject[2])
        if sxm_inject is not None:
            self.fabric.inject(c, sxm_inject[0], sxm_inject[1], SLICE_SXM, sxm_inject[2])
        if vxm_inject is not None:
            self.fabric.inject(c, vxm_inject[0], vxm_inject[1], SLICE_VXM, vxm_inject[2])
        if mem1_inject is not None:
            self.fabric.inject(c, mem1_inject[0], mem1_inject[1], SLICE_MEM1, mem1_inject[2])

        for o_dir, o_sid, o_vec in self.mxm.pop_completed_outputs(c):
            self.fabric.inject(c, o_dir, o_sid, SLICE_MXM, o_vec)
            if trace_row["MXM"] == ".":
                trace_row["MXM"] = "o"

        self.fabric.advance_clock_edge(c)
        self.gantt_trace.append(trace_row)
