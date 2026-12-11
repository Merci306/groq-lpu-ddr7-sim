"""High-level compiler driver combining DDR7 physical layout, FP8/INT8 online dequantization, and VLIW codegen."""

from __future__ import annotations

from typing import Dict, List, Optional

from ..config import ChipConfig, DDR7Config
from ..hardware.ddr7 import DDR7MemorySubsystem
from ..isa.bundle import VLIWBundle
from ..quantization import PrecisionMode
from .ir import SwiGLUGraphIR
from .layout_pass import DDR7LayoutPass
from .scheduler import CycleExactScheduler


class DeterministicLPUCompiler:
    """End-to-end static deterministic compiler for LPU + Tier-2 DDR7."""

    def __init__(self, ddr7_cfg: Optional[DDR7Config] = None, chip_cfg: Optional[ChipConfig] = None):
        self.chip_cfg = chip_cfg or ChipConfig()
        self.ddr7_cfg = ddr7_cfg or DDR7Config()
        self.layout_pass = DDR7LayoutPass(self.chip_cfg, self.ddr7_cfg)
        self.scheduler = CycleExactScheduler(self.chip_cfg, self.ddr7_cfg)

    def map_weights_to_ddr7(
        self,
        ir: SwiGLUGraphIR,
        target_ddr7: DDR7MemorySubsystem,
        precision: PrecisionMode = PrecisionMode.FP64,
    ) -> Dict[str, List[List[str]]]:
        return self.layout_pass.apply(ir, target_ddr7, self.scheduler.shadow_ddr7, precision=precision)

    def compile_swiglu(
        self, ir: SwiGLUGraphIR, tile_map: Dict[str, List[List[str]]], opt_level: int = 2
    ) -> List[VLIWBundle]:
        self.scheduler.reset()
        w = self.chip_cfg.tile_width
        batch_rows, k_dim = ir.x.shape
        _, n_dim = ir.w_gate.shape
        d_dim, _ = ir.w_down_t.shape
        if not (1 <= batch_rows <= w):
            raise ValueError(f"batch_rows must be in [1, {w}], got {batch_rows}")

        k_tiles = k_dim // w
        n_tiles = n_dim // w
        d_tiles = d_dim // w

        # Accumulator vreg bases for GATE / UP / DOWN rows. Legacy layout 0/16/32 only holds batch <= 16
        # (larger batches alias GATE onto UP); widen the stride for bigger batches.
        vstride = max(16, batch_rows)
        v_gate, v_up, v_down = 0, vstride, 2 * vstride
        if v_down + batch_rows > self.chip_cfg.num_vregs:
            raise ValueError(
                f"batch_rows={batch_rows} needs {v_down + batch_rows} VXM vregs > num_vregs={self.chip_cfg.num_vregs}"
            )

        tasks = []
        for j in range(n_tiles):
            for i in range(k_tiles):
                tasks.append(("GATE", tile_map["W_gate"][i][j], False, "MEM0", f"X_{i}", v_gate, i == 0, None, None))
            for i in range(k_tiles):
                post_slot = f"HID_{j}" if i == k_tiles - 1 else None
                tasks.append(("UP", tile_map["W_up"][i][j], False, "MEM0", f"X_{i}", v_up, i == 0, None, post_slot))

        for m in range(d_tiles):
            for j in range(n_tiles):
                emit_slot = f"OUT_{m}" if j == n_tiles - 1 else None
                tasks.append(
                    ("DOWN", tile_map["W_down_t"][m][j], True, "MEM1", f"HID_{j}", v_down, j == 0, emit_slot, None)
                )

        ping_pong_slots = ["W_PING", "W_PONG"]
        slot_min_next_arrival = {"W_PING": 0, "W_PONG": 0}
        slot_earliest_issue = {"W_PING": 0, "W_PONG": 0}
        mxm_bank_free_for_iw = {0: 0, 1: 0}
        hidden_slot_ready: Dict[str, int] = {}
        compute_ordering_cursor = 0
        ddr7_min_flight = self.ddr7_cfg.t_rcd + self.ddr7_cfg.t_cl + self.ddr7_cfg.t_phy

        for idx, (_, tid, need_t, act_bank, act_slot, vreg_base, clear_acc, emit_slot, post_silu_slot) in enumerate(
            tasks
        ):
            if opt_level == 0:
                sram_slot = "W_PING"
                w_bank = 0
                dma_issue_lb = compute_ordering_cursor
                dma_arrival_lb = compute_ordering_cursor
            else:
                sram_slot = ping_pong_slots[idx % 2]
                w_bank = idx % 2
                dma_issue_lb = slot_earliest_issue[sram_slot]
                dma_arrival_lb = slot_min_next_arrival[sram_slot]

            sram_data_ready = self.scheduler.schedule_dma_prefetch(dma_issue_lb, dma_arrival_lb, tid, sram_slot)
            tile_scale = self.scheduler.shadow_ddr7.get_tile_scale(tid)

            iw_earliest = max(sram_data_ready, mxm_bank_free_for_iw[w_bank])
            if opt_level == 0:
                iw_earliest = max(iw_earliest, compute_ordering_cursor)

            last_sram_read_c, mxm_w_ready_c = self.scheduler.schedule_install_weights(
                iw_earliest,
                sram_slot,
                tid,
                w_bank,
                transpose_via_sxm=need_t,
                dequant_scale=tile_scale,
            )

            slot_min_next_arrival[sram_slot] = last_sram_read_c + 1
            slot_earliest_issue[sram_slot] = max(0, last_sram_read_c - ddr7_min_flight)

            matvec_earliest = max(mxm_w_ready_c, compute_ordering_cursor)
            if act_bank == "MEM1":
                matvec_earliest = max(matvec_earliest, hidden_slot_ready[act_slot])

            stage_done_c = self.scheduler.schedule_matvec_acc(
                earliest_cycle=matvec_earliest,
                act_bank=act_bank,
                act_slot=act_slot,
                batch_rows=batch_rows,
                w_bank=w_bank,
                vreg_base=vreg_base,
                clear_acc=clear_acc,
                emit_to_mem1_slot=emit_slot,
            )

            mxm_bank_free_for_iw[w_bank] = matvec_earliest + batch_rows + 2
            compute_ordering_cursor = matvec_earliest + batch_rows

            if post_silu_slot is not None:
                silu_done = self.scheduler.schedule_silu_mul_to_mem1(
                    earliest_cycle=stage_done_c,
                    batch_rows=batch_rows,
                    gate_vreg_base=v_gate,
                    up_vreg_base=v_up,
                    dst_mem1_slot=post_silu_slot,
                )
                hidden_slot_ready[post_silu_slot] = silu_done
                compute_ordering_cursor = max(compute_ordering_cursor, silu_done - 1)
            elif opt_level == 0:
                compute_ordering_cursor = stage_done_c

        return self.scheduler.pack_bundles()
