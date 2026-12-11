"""Multi-chip lockstep LPU + DDR7 cluster simulator connected over DeterministicC2CRing."""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

from ..config import C2CConfig, ChipConfig, DDR7Config
from ..errors import DeterministicHazardError, SRAMTagHazardError
from ..isa.bundle import VLIWBundle
from ..isa.instructions import C2COp
from .c2c_fabric import DeterministicC2CRing
from .chip import LPUChipSimulator
from .ddr7 import DDR7MemorySubsystem


class LPUClusterSimulator:
    """
    Synchronized global-clock multi-LPU cluster (`1, 2, 4, 8, ...` chips).
    Supports Tensor Parallelism, Pipeline Parallelism (`1F1B` / `GPipe` / Micro-batch Inference),
    and Prefill-Decode Disaggregated sub-clusters with zero-FIFO C2C KV-Cache page migration.
    """

    def __init__(
        self,
        num_chips: int,
        ddr7_cfg: Optional[DDR7Config] = None,
        chip_cfg: Optional[ChipConfig] = None,
        c2c_cfg: Optional[C2CConfig] = None,
    ):
        self.num_chips = num_chips
        self.ddr7_cfg = ddr7_cfg or DDR7Config()
        self.chip_cfg = chip_cfg or ChipConfig()
        self.c2c_cfg = c2c_cfg or C2CConfig()

        self.ddr7_nodes: List[DDR7MemorySubsystem] = [
            DDR7MemorySubsystem(self.ddr7_cfg, tile_width=self.chip_cfg.tile_width)
            for _ in range(num_chips)
        ]
        self.chips: List[LPUChipSimulator] = [
            LPUChipSimulator(self.ddr7_nodes[r], chip_cfg=self.chip_cfg) for r in range(num_chips)
        ]
        self.c2c_ring = DeterministicC2CRing(num_chips, c2c_cfg=self.c2c_cfg, chip_cfg=self.chip_cfg)
        self.c2c_events: List[Tuple[int, int, str]] = []  # (cycle, rank, detail)

    def run_spmd_program(self, program: List[VLIWBundle]) -> None:
        """Run a homogeneous SPMD VLIW binary identically in lockstep across all `num_chips` LPUs."""
        self.run_per_rank_programs([program for _ in range(self.num_chips)])

    def run_per_rank_programs(self, programs: List[List[VLIWBundle]]) -> None:
        """Run per-rank VLIW programs in global cycle-by-cycle lockstep across all `num_chips` LPUs."""
        if len(programs) != self.num_chips:
            raise ValueError(f"Expected {self.num_chips} rank programs, got {len(programs)}")

        max_cycles = max((len(p) for p in programs), default=0)
        self.c2c_ring.reset()
        self.c2c_events.clear()

        for chip in self.chips:
            chip.cycle = 0
            chip.ddr7.reset_timing_state()
            chip.fabric.reset()
            chip.mxm.reset_pipeline()
            chip.pending_dma_writes.clear()
            chip.last_dma_written_cells.clear()
            chip.gantt_trace.clear()
            chip.cycle_events.clear()
            for k in chip.stats:
                chip.stats[k] = 0

        nop = VLIWBundle()
        for c in range(max_cycles):
            # 1. Step all 6 on-chip spatial slices on every LPU chip at cycle `c`
            for rank, chip in enumerate(self.chips):
                chip.cycle = c
                bundle = programs[rank][c] if c < len(programs[rank]) else nop
                chip._step_cycle(bundle)

            # 2. Step the 7th C2C transceiver slot across all chips (RX & TX decoupled via pending_forwards)
            pending_forwards: List[Tuple[int, np.ndarray, Optional[int]]] = []
            for rank, chip in enumerate(self.chips):
                bundle = programs[rank][c] if c < len(programs[rank]) else nop
                op = bundle.c2c
                if op is None:
                    continue
                self._check_c2c_sram_collision(c, rank, chip, bundle, op)
                self._exec_c2c_op(c, rank, chip, op, pending_forwards)

            for src_rank, fwd_vec, dst_rank in pending_forwards:
                self.c2c_ring.transmit(c, src_rank, fwd_vec, dst_rank=dst_rank)

            # 3. Enforce strict zero-FIFO C2C arrival consumption check at end of cycle `c`
            self.c2c_ring.end_of_cycle_check(c)

        # 4. Final drain assertions across all chips & C2C ring
        for chip in self.chips:
            chip.stats["stream_hops"] = chip.fabric.total_hops
            chip.fabric.assert_drained()
            chip.mxm.assert_drained()
            if chip.pending_dma_writes:
                raise DeterministicHazardError("Cluster terminated with pending DDR7 DMA bursts")
        self.c2c_ring.assert_drained()

    def _check_c2c_sram_collision(
        self, cycle: int, rank: int, chip: LPUChipSimulator, bundle: VLIWBundle, op: C2COp
    ) -> None:
        rows = (op.row, op.row + 1) if "PACK2" in op.kind or "UNPACK2" in op.kind else (op.row,)
        is_c2c_write = op.kind in ("RECV_ACC", "RECV_WRITE", "RECV_UNPACK2_8BIT")
        if op.bank == "MEM1" and bundle.mem1 is not None and bundle.mem1.slot == op.slot and bundle.mem1.row in rows:
            if bundle.mem1.kind == "WRITE" or is_c2c_write:
                raise SRAMTagHazardError(
                    f"[Cycle {cycle}] Rank {rank} MEM1 access collided with C2C {op.kind} on {op.slot}[{bundle.mem1.row}]"
                )
        if op.bank == "MEM0":
            for r in rows:
                if is_c2c_write and (op.slot, r) in chip.last_dma_written_cells:
                    raise SRAMTagHazardError(
                        f"[Cycle {cycle}] Rank {rank} MEM0 DMA writeback collided with C2C {op.kind} on {op.slot}[{r}]"
                    )
            if bundle.mem0 is not None and bundle.mem0.slot == op.slot and bundle.mem0.row in rows:
                if bundle.mem0.kind == "WRITE" or is_c2c_write:
                    raise SRAMTagHazardError(
                        f"[Cycle {cycle}] Rank {rank} MEM0 access collided with C2C {op.kind} on {op.slot}[{bundle.mem0.row}]"
                    )

    def _exec_c2c_op(
        self,
        cycle: int,
        rank: int,
        chip: LPUChipSimulator,
        op: C2COp,
        pending_forwards: List[Tuple[int, np.ndarray, Optional[int]]],
    ) -> None:
        sram = chip.mem0 if op.bank == "MEM0" else chip.mem1

        if op.kind == "SEND":
            vec = sram.stream_read_row(cycle, op.slot, op.row, expected_tag=op.tag)
            self.c2c_ring.transmit(cycle, rank, vec, dst_rank=op.dst_rank)
            chip.gantt_trace[-1]["C2C"] = "T"
            self.c2c_events.append((cycle, rank, f"SEND {op.bank}:{op.slot}[{op.row}]"))
            return

        if op.kind == "SEND_PACK2_8BIT":
            v0 = sram.stream_read_row(cycle, op.slot, op.row, expected_tag=op.tag)
            v1 = sram.stream_read_row(cycle, op.slot, op.row + 1, expected_tag=op.tag)
            packed = np.stack([v0, v1], axis=0)
            self.c2c_ring.transmit(cycle, rank, packed, dst_rank=op.dst_rank)
            chip.gantt_trace[-1]["C2C"] = "P"
            self.c2c_events.append((cycle, rank, f"SEND_PACK2 {op.bank}:{op.slot}[{op.row}..{op.row+1}]"))
            return

        if op.kind == "RECV_ACC":
            rx_vec = self.c2c_ring.receive(cycle, rank)
            cur = sram.stream_read_row(cycle, op.slot, op.row)
            updated = cur + rx_vec
            sram.stream_write_row(cycle, op.slot, op.row, updated, tag=op.tag)
            if op.forward_mode == "raw":
                pending_forwards.append((rank, rx_vec, op.dst_rank))
                chip.gantt_trace[-1]["C2C"] = "F"
            elif op.forward_mode == "accum":
                pending_forwards.append((rank, updated, op.dst_rank))
                chip.gantt_trace[-1]["C2C"] = "F"
            else:
                chip.gantt_trace[-1]["C2C"] = "R"
            self.c2c_events.append((cycle, rank, f"RECV_ACC {op.bank}:{op.slot}[{op.row}] ({op.forward_mode})"))
            return

        if op.kind == "RECV_WRITE":
            rx_vec = self.c2c_ring.receive(cycle, rank)
            if not sram.has_slot(op.slot):
                sram.allocate_slot(op.slot)
            sram.stream_write_row(cycle, op.slot, op.row, rx_vec, tag=op.tag)
            if op.forward_mode == "raw":
                pending_forwards.append((rank, rx_vec, op.dst_rank))
                chip.gantt_trace[-1]["C2C"] = "G"
            else:
                chip.gantt_trace[-1]["C2C"] = "W"
            self.c2c_events.append((cycle, rank, f"RECV_WRITE {op.bank}:{op.slot}[{op.row}]"))
            return

        if op.kind == "RECV_UNPACK2_8BIT":
            rx_packed = self.c2c_ring.receive(cycle, rank)
            if not sram.has_slot(op.slot):
                sram.allocate_slot(op.slot)
            sram.stream_write_row(cycle, op.slot, op.row, rx_packed[0], tag=op.tag)
            sram.stream_write_row(cycle, op.slot, op.row + 1, rx_packed[1], tag=op.tag)
            chip.gantt_trace[-1]["C2C"] = "U"
            self.c2c_events.append((cycle, rank, f"RECV_UNPACK2 {op.bank}:{op.slot}[{op.row}..{op.row+1}]"))
            return

        raise ValueError(f"Unknown C2COp kind: {op.kind}")
