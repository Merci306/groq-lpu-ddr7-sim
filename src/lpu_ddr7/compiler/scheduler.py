"""Compiler Pass 2 & Pass 3: Refresh-aware DMA scheduling, inline SXM/VXM dequantization, and VLIW packing."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from ..config import (
    ChipConfig,
    DDR7Config,
    SLICE_MEM0,
    SLICE_MEM1,
    SLICE_MXM,
    SLICE_SXM,
    SLICE_VXM,
)
from ..errors import DeterministicHazardError
from ..hardware.ddr7 import DDR7MemorySubsystem
from ..isa.bundle import VLIWBundle
from ..isa.instructions import DMAOp, MEMOp, MXMOp, StreamDir, SXMOp, VXMOp


class CycleExactScheduler:
    """
    Maintains exact cycle-by-cycle VLIW slot & 1D stream lane reservation tables,
    plus a 1:1 shadow DDR7 state machine to schedule around REFpb refresh windows.
    """

    def __init__(self, chip_cfg: ChipConfig, ddr7_cfg: DDR7Config):
        self.chip_cfg = chip_cfg
        self.ddr7_cfg = ddr7_cfg
        self.bundles: Dict[int, Dict[str, object]] = {}
        self.stream_out_busy: Set[Tuple[int, StreamDir, int, int]] = set()
        self.shadow_ddr7 = DDR7MemorySubsystem(ddr7_cfg, tile_width=chip_cfg.tile_width)
        self.sxm_transpose_free_cycle: int = 0
        self.last_scheduled_act_read_cycle: int = 0

    def reset(self) -> None:
        self.bundles.clear()
        self.stream_out_busy.clear()
        self.shadow_ddr7.reset_timing_state()
        self.sxm_transpose_free_cycle = 0
        self.last_scheduled_act_read_cycle = 0

    def slot_free(self, cycle: int, slot_key: str) -> bool:
        return slot_key not in self.bundles.get(cycle, {})

    def set_slot(self, cycle: int, slot_key: str, op: object) -> None:
        if not self.slot_free(cycle, slot_key):
            raise RuntimeError(f"Compiler internal error: VLIW slot '{slot_key}' conflict at cycle {cycle}")
        self.bundles.setdefault(cycle, {})[slot_key] = op

    def find_free_stream(
        self, inject_cycle: int, direction: StreamDir, src_slice: int, dst_slice: int
    ) -> Optional[int]:
        dist = abs(dst_slice - src_slice)
        step = 1 if direction == StreamDir.EAST else -1
        assert (dst_slice - src_slice) == dist * step and dist >= 1

        for sid in range(self.chip_cfg.num_streams):
            if all(
                (inject_cycle + k, direction, sid, src_slice + k * step) not in self.stream_out_busy
                for k in range(dist)
            ):
                return sid
        return None

    def reserve_stream(
        self, inject_cycle: int, direction: StreamDir, sid: int, src_slice: int, dst_slice: int
    ) -> int:
        dist = abs(dst_slice - src_slice)
        step = 1 if direction == StreamDir.EAST else -1
        for k in range(dist):
            key = (inject_cycle + k, direction, sid, src_slice + k * step)
            assert key not in self.stream_out_busy
            self.stream_out_busy.add(key)
        return inject_cycle + dist

    def schedule_dma_prefetch(
        self, earliest_issue_cycle: int, min_first_arrival_cycle: int, tile_id: str, dst_slot: str
    ) -> int:
        c = earliest_issue_cycle
        while True:
            if not self.slot_free(c, "dma"):
                c += 1
                continue
            snap_act = dict(self.shadow_ddr7.bank_next_act_ready)
            snap_row = dict(self.shadow_ddr7.bank_open_row)
            snap_col = dict(self.shadow_ddr7.subch_last_col_info)
            try:
                arrivals, _ = self.shadow_ddr7.compute_and_validate_burst(c, tile_id, check_hardware_state=True)
                if min(arrivals) < min_first_arrival_cycle:
                    self.shadow_ddr7.bank_next_act_ready = snap_act
                    self.shadow_ddr7.bank_open_row = snap_row
                    self.shadow_ddr7.subch_last_col_info = snap_col
                    c += 1
                    continue
                self.set_slot(c, "dma", DMAOp(tile_id=tile_id, dst_sram_slot=dst_slot))
                return max(arrivals)
            except DeterministicHazardError:
                self.shadow_ddr7.bank_next_act_ready = snap_act
                self.shadow_ddr7.bank_open_row = snap_row
                self.shadow_ddr7.subch_last_col_info = snap_col
                c += 1

    def schedule_install_weights(
        self,
        earliest_cycle: int,
        sram_slot: str,
        tile_id: str,
        w_bank: int,
        transpose_via_sxm: bool = False,
        dequant_scale: float = 1.0,
    ) -> Tuple[int, int]:
        w = self.chip_cfg.tile_width
        if not transpose_via_sxm and dequant_scale == 1.0:
            dist = SLICE_MXM - SLICE_MEM0
            last_mem_read = earliest_cycle
            last_mxm_ready = earliest_cycle
            c_cursor = earliest_cycle

            for r in range(w):
                while True:
                    if self.slot_free(c_cursor, "mem0") and self.slot_free(c_cursor + dist, "mxm"):
                        sid = self.find_free_stream(c_cursor, StreamDir.EAST, SLICE_MEM0, SLICE_MXM)
                        if sid is not None:
                            arr_c = self.reserve_stream(c_cursor, StreamDir.EAST, sid, SLICE_MEM0, SLICE_MXM)
                            self.set_slot(
                                c_cursor,
                                "mem0",
                                MEMOp("READ", sram_slot, r, StreamDir.EAST, sid, expected_tag=tile_id),
                            )
                            self.set_slot(arr_c, "mxm", MXMOp("INSTALL_WEIGHT", w_bank, StreamDir.EAST, sid, row=r))
                            last_mem_read = c_cursor
                            last_mxm_ready = arr_c + 1
                            c_cursor += 1
                            break
                    c_cursor += 1
            return last_mem_read, last_mxm_ready

        if not transpose_via_sxm and dequant_scale != 1.0:
            last_mem_read = earliest_cycle
            last_mxm_ready = earliest_cycle
            c_cursor = earliest_cycle
            for r in range(w):
                while True:
                    t_mem = c_cursor
                    t_sxm = t_mem + (SLICE_SXM - SLICE_MEM0)
                    t_mxm = t_sxm + (SLICE_MXM - SLICE_SXM)
                    if self.slot_free(t_mem, "mem0") and self.slot_free(t_sxm, "sxm") and self.slot_free(t_mxm, "mxm"):
                        sid1 = self.find_free_stream(t_mem, StreamDir.EAST, SLICE_MEM0, SLICE_SXM)
                        sid2 = self.find_free_stream(t_sxm, StreamDir.EAST, SLICE_SXM, SLICE_MXM)
                        if sid1 is not None and sid2 is not None:
                            self.reserve_stream(t_mem, StreamDir.EAST, sid1, SLICE_MEM0, SLICE_SXM)
                            self.reserve_stream(t_sxm, StreamDir.EAST, sid2, SLICE_SXM, SLICE_MXM)
                            self.set_slot(
                                t_mem,
                                "mem0",
                                MEMOp("READ", sram_slot, r, StreamDir.EAST, sid1, expected_tag=tile_id),
                            )
                            self.set_slot(
                                t_sxm,
                                "sxm",
                                SXMOp(
                                    "DEQUANT_ROUTE",
                                    in_dir=StreamDir.EAST,
                                    in_stream=sid1,
                                    out_dir=StreamDir.EAST,
                                    out_stream=sid2,
                                    dequant_scale=dequant_scale,
                                ),
                            )
                            self.set_slot(t_mxm, "mxm", MXMOp("INSTALL_WEIGHT", w_bank, StreamDir.EAST, sid2, row=r))
                            last_mem_read = t_mem
                            last_mxm_ready = t_mxm + 1
                            c_cursor += 1
                            break
                    c_cursor += 1
            return last_mem_read, last_mxm_ready

        c_cursor = max(earliest_cycle, self.sxm_transpose_free_cycle - 1)
        last_mem_read = c_cursor
        last_sxm_load = c_cursor
        for r in range(w):
            while True:
                t_mem = c_cursor
                t_sxm = t_mem + (SLICE_SXM - SLICE_MEM0)
                if (
                    t_sxm >= self.sxm_transpose_free_cycle
                    and self.slot_free(t_mem, "mem0")
                    and self.slot_free(t_sxm, "sxm")
                ):
                    sid = self.find_free_stream(t_mem, StreamDir.EAST, SLICE_MEM0, SLICE_SXM)
                    if sid is not None:
                        self.reserve_stream(t_mem, StreamDir.EAST, sid, SLICE_MEM0, SLICE_SXM)
                        self.set_slot(
                            t_mem,
                            "mem0",
                            MEMOp("READ", sram_slot, r, StreamDir.EAST, sid, expected_tag=tile_id),
                        )
                        self.set_slot(
                            t_sxm, "sxm", SXMOp("TRANSPOSE_LOAD", in_dir=StreamDir.EAST, in_stream=sid, index=r)
                        )
                        last_mem_read = t_mem
                        last_sxm_load = t_sxm
                        c_cursor += 1
                        break
                c_cursor += 1

        emit_cursor = last_sxm_load + 1
        last_mxm_ready = emit_cursor
        for col in range(w):
            while True:
                t_sxm = emit_cursor
                t_mxm = t_sxm + (SLICE_MXM - SLICE_SXM)
                if self.slot_free(t_sxm, "sxm") and self.slot_free(t_mxm, "mxm"):
                    sid = self.find_free_stream(t_sxm, StreamDir.EAST, SLICE_SXM, SLICE_MXM)
                    if sid is not None:
                        self.reserve_stream(t_sxm, StreamDir.EAST, sid, SLICE_SXM, SLICE_MXM)
                        self.set_slot(
                            t_sxm,
                            "sxm",
                            SXMOp(
                                "TRANSPOSE_EMIT",
                                out_dir=StreamDir.EAST,
                                out_stream=sid,
                                index=col,
                                dequant_scale=dequant_scale,
                            ),
                        )
                        self.set_slot(t_mxm, "mxm", MXMOp("INSTALL_WEIGHT", w_bank, StreamDir.EAST, sid, row=col))
                        self.sxm_transpose_free_cycle = t_sxm + 1
                        last_mxm_ready = t_mxm + 1
                        emit_cursor += 1
                        break
                emit_cursor += 1

        return last_mem_read, last_mxm_ready

    def schedule_matvec_acc(
        self,
        earliest_cycle: int,
        act_bank: str,
        act_slot: str,
        batch_rows: int,
        w_bank: int,
        vreg_base: int,
        clear_acc: bool,
        emit_to_mem1_slot: Optional[str] = None,
        vxm_dequant_scale: float = 1.0,
        emit_tag: Optional[str] = None,
        expected_act_tag_override: Optional[str] = None,
        per_row_vxm_scales: Optional[List[float]] = None,
    ) -> int:
        src_slice = SLICE_MEM0 if act_bank == "MEM0" else SLICE_MEM1
        src_slot_key = "mem0" if act_bank == "MEM0" else "mem1"
        in_dir = StreamDir.EAST if src_slice < SLICE_MXM else StreamDir.WEST
        dist_to_mxm = abs(SLICE_MXM - src_slice)
        dist_mxm_to_vxm = SLICE_VXM - SLICE_MXM
        dist_vxm_to_mem1 = SLICE_MEM1 - SLICE_VXM

        c_cursor = earliest_cycle
        done_cycle = earliest_cycle
        last_mem_read = earliest_cycle

        for b in range(batch_rows):
            row_scale = per_row_vxm_scales[b] if per_row_vxm_scales is not None else vxm_dequant_scale
            while True:
                t_mem = c_cursor
                t_mxm = t_mem + dist_to_mxm
                t_mxm_inj = t_mxm + self.chip_cfg.mxm_latency - 1
                t_vxm = t_mxm_inj + dist_mxm_to_vxm
                t_mem1 = t_vxm + dist_vxm_to_mem1

                slots_ok = (
                    self.slot_free(t_mem, src_slot_key)
                    and self.slot_free(t_mxm, "mxm")
                    and self.slot_free(t_vxm, "vxm")
                    and (emit_to_mem1_slot is None or self.slot_free(t_mem1, "mem1"))
                )
                if slots_ok:
                    sid_in = self.find_free_stream(t_mem, in_dir, src_slice, SLICE_MXM)
                    sid_mid = self.find_free_stream(t_mxm_inj, StreamDir.EAST, SLICE_MXM, SLICE_VXM)
                    sid_out = (
                        self.find_free_stream(t_vxm, StreamDir.EAST, SLICE_VXM, SLICE_MEM1)
                        if emit_to_mem1_slot is not None
                        else 0
                    )
                    if sid_in is not None and sid_mid is not None and sid_out is not None:
                        self.reserve_stream(t_mem, in_dir, sid_in, src_slice, SLICE_MXM)
                        self.reserve_stream(t_mxm_inj, StreamDir.EAST, sid_mid, SLICE_MXM, SLICE_VXM)
                        out_dir_opt = None
                        out_sid_opt = None
                        if emit_to_mem1_slot is not None:
                            self.reserve_stream(t_vxm, StreamDir.EAST, sid_out, SLICE_VXM, SLICE_MEM1)
                            out_dir_opt = StreamDir.EAST
                            out_sid_opt = sid_out
                            self.set_slot(
                                t_mem1,
                                "mem1",
                                MEMOp("WRITE", emit_to_mem1_slot, b, StreamDir.EAST, sid_out, expected_tag=emit_tag),
                            )

                        expected_act_tag = (
                            expected_act_tag_override
                            if expected_act_tag_override is not None
                            else (act_slot if act_bank == "MEM0" else None)
                        )
                        self.set_slot(
                            t_mem,
                            src_slot_key,
                            MEMOp("READ", act_slot, b, in_dir, sid_in, expected_tag=expected_act_tag),
                        )
                        self.set_slot(
                            t_mxm,
                            "mxm",
                            MXMOp("MATVEC", w_bank, in_dir, sid_in, out_dir=StreamDir.EAST, out_stream=sid_mid),
                        )
                        self.set_slot(
                            t_vxm,
                            "vxm",
                            VXMOp(
                                "ACC",
                                vreg_dst=vreg_base + b,
                                in_dir=StreamDir.EAST,
                                in_stream=sid_mid,
                                clear=clear_acc,
                                out_dir=out_dir_opt,
                                out_stream=out_sid_opt,
                                dequant_scale=row_scale,
                            ),
                        )
                        last_mem_read = t_mem
                        done_cycle = max(done_cycle, (t_mem1 + 1) if emit_to_mem1_slot else (t_vxm + 1))
                        c_cursor += 1
                        break
                c_cursor += 1

        self.last_scheduled_act_read_cycle = last_mem_read
        return done_cycle

    def schedule_mem1_to_mem0_copy(
        self,
        earliest_cycle: int,
        src_mem1_slot: str,
        src_row: int,
        dst_mem0_slot: str,
        dst_row: int,
        dst_tag: Optional[str] = None,
    ) -> int:
        dist = SLICE_MEM1 - SLICE_MEM0
        c = earliest_cycle
        while True:
            t_m1 = c
            t_m0 = c + dist
            if self.slot_free(t_m1, "mem1") and self.slot_free(t_m0, "mem0"):
                sid = self.find_free_stream(t_m1, StreamDir.WEST, SLICE_MEM1, SLICE_MEM0)
                if sid is not None:
                    self.reserve_stream(t_m1, StreamDir.WEST, sid, SLICE_MEM1, SLICE_MEM0)
                    self.set_slot(t_m1, "mem1", MEMOp("READ", src_mem1_slot, src_row, StreamDir.WEST, sid))
                    self.set_slot(
                        t_m0, "mem0", MEMOp("WRITE", dst_mem0_slot, dst_row, StreamDir.WEST, sid, expected_tag=dst_tag)
                    )
                    return t_m0 + 1
            c += 1

    def schedule_mem1_accumulate(
        self,
        earliest_cycle: int,
        src_mem1_slot: str,
        src_row: int,
        acc_mem1_slot: str,
        acc_row: int,
        scratch_vreg: int = 96,
    ) -> int:
        dist = SLICE_MEM1 - SLICE_VXM
        c = earliest_cycle
        while True:
            t_m1 = c
            t_vx = c + dist
            if self.slot_free(t_m1, "mem1") and self.slot_free(t_vx, "vxm"):
                sid = self.find_free_stream(t_m1, StreamDir.WEST, SLICE_MEM1, SLICE_VXM)
                if sid is not None:
                    self.reserve_stream(t_m1, StreamDir.WEST, sid, SLICE_MEM1, SLICE_VXM)
                    self.set_slot(t_m1, "mem1", MEMOp("READ", acc_mem1_slot, acc_row, StreamDir.WEST, sid))
                    self.set_slot(
                        t_vx,
                        "vxm",
                        VXMOp("ACC", vreg_dst=scratch_vreg, in_dir=StreamDir.WEST, in_stream=sid, clear=True),
                    )
                    c = t_vx + 1
                    break
            c += 1

        while True:
            t_m1_r = c
            t_vx = c + dist
            t_m1_w = t_vx + dist
            if self.slot_free(t_m1_r, "mem1") and self.slot_free(t_vx, "vxm") and self.slot_free(t_m1_w, "mem1"):
                sid_w = self.find_free_stream(t_m1_r, StreamDir.WEST, SLICE_MEM1, SLICE_VXM)
                sid_e = self.find_free_stream(t_vx, StreamDir.EAST, SLICE_VXM, SLICE_MEM1)
                if sid_w is not None and sid_e is not None:
                    self.reserve_stream(t_m1_r, StreamDir.WEST, sid_w, SLICE_MEM1, SLICE_VXM)
                    self.reserve_stream(t_vx, StreamDir.EAST, sid_e, SLICE_VXM, SLICE_MEM1)
                    self.set_slot(t_m1_r, "mem1", MEMOp("READ", src_mem1_slot, src_row, StreamDir.WEST, sid_w))
                    self.set_slot(
                        t_vx,
                        "vxm",
                        VXMOp(
                            "ACC",
                            vreg_dst=scratch_vreg,
                            in_dir=StreamDir.WEST,
                            in_stream=sid_w,
                            clear=False,
                            out_dir=StreamDir.EAST,
                            out_stream=sid_e,
                        ),
                    )
                    self.set_slot(t_m1_w, "mem1", MEMOp("WRITE", acc_mem1_slot, acc_row, StreamDir.EAST, sid_e))
                    return t_m1_w + 1
            c += 1

    def schedule_silu_mul_to_mem1(
        self,
        earliest_cycle: int,
        batch_rows: int,
        gate_vreg_base: int,
        up_vreg_base: int,
        dst_mem1_slot: str,
        emit_tag: Optional[str] = None,
    ) -> int:
        c_cursor = earliest_cycle
        done_cycle = earliest_cycle
        for b in range(batch_rows):
            while True:
                t_vxm = c_cursor
                t_mem1 = t_vxm + (SLICE_MEM1 - SLICE_VXM)
                if self.slot_free(t_vxm, "vxm") and self.slot_free(t_mem1, "mem1"):
                    sid = self.find_free_stream(t_vxm, StreamDir.EAST, SLICE_VXM, SLICE_MEM1)
                    if sid is not None:
                        self.reserve_stream(t_vxm, StreamDir.EAST, sid, SLICE_VXM, SLICE_MEM1)
                        self.set_slot(
                            t_vxm,
                            "vxm",
                            VXMOp(
                                "SILU_MUL_EMIT",
                                vreg_dst=gate_vreg_base + b,
                                vreg_src2=up_vreg_base + b,
                                out_dir=StreamDir.EAST,
                                out_stream=sid,
                            ),
                        )
                        self.set_slot(
                            t_mem1, "mem1", MEMOp("WRITE", dst_mem1_slot, b, StreamDir.EAST, sid, expected_tag=emit_tag)
                        )
                        done_cycle = max(done_cycle, t_mem1 + 1)
                        c_cursor += 1
                        break
                c_cursor += 1
        return done_cycle

    def schedule_swiglu_bwd_vxm(
        self,
        earliest_cycle: int,
        batch_rows: int,
        dh_vreg_base: int,
        g_scratch_vreg_base: int,
        saved_g_mem1_slot: str,
        saved_g_tag: str,
        saved_u_mem1_slot: str,
        saved_u_tag: str,
        dst_du_mem1_slot: str,
        dst_dg_mem1_slot: str,
    ) -> Tuple[int, int]:
        dist = SLICE_MEM1 - SLICE_VXM
        c_cursor = earliest_cycle
        last_saved_read = earliest_cycle
        done_cycle = earliest_cycle

        for b in range(batch_rows):
            while True:
                t_m1 = c_cursor
                t_vx = t_m1 + dist
                if self.slot_free(t_m1, "mem1") and self.slot_free(t_vx, "vxm"):
                    sid_w = self.find_free_stream(t_m1, StreamDir.WEST, SLICE_MEM1, SLICE_VXM)
                    if sid_w is not None:
                        self.reserve_stream(t_m1, StreamDir.WEST, sid_w, SLICE_MEM1, SLICE_VXM)
                        self.set_slot(
                            t_m1,
                            "mem1",
                            MEMOp("READ", saved_g_mem1_slot, b, StreamDir.WEST, sid_w, expected_tag=saved_g_tag),
                        )
                        self.set_slot(
                            t_vx,
                            "vxm",
                            VXMOp("LOAD_VREG", vreg_dst=g_scratch_vreg_base + b, in_dir=StreamDir.WEST, in_stream=sid_w),
                        )
                        c_cursor = t_vx + 1
                        break
                c_cursor += 1

            while True:
                t_vx = c_cursor
                t_m1 = t_vx + dist
                if self.slot_free(t_vx, "vxm") and self.slot_free(t_m1, "mem1"):
                    sid_e = self.find_free_stream(t_vx, StreamDir.EAST, SLICE_VXM, SLICE_MEM1)
                    if sid_e is not None:
                        self.reserve_stream(t_vx, StreamDir.EAST, sid_e, SLICE_VXM, SLICE_MEM1)
                        self.set_slot(
                            t_vx,
                            "vxm",
                            VXMOp(
                                "SWIGLU_BWD_DU_EMIT",
                                vreg_dst=dh_vreg_base + b,
                                vreg_src2=g_scratch_vreg_base + b,
                                out_dir=StreamDir.EAST,
                                out_stream=sid_e,
                            ),
                        )
                        self.set_slot(t_m1, "mem1", MEMOp("WRITE", dst_du_mem1_slot, b, StreamDir.EAST, sid_e))
                        c_cursor = t_vx + 1
                        done_cycle = max(done_cycle, t_m1 + 1)
                        break
                c_cursor += 1

            while True:
                t_m1_r = c_cursor
                t_vx = t_m1_r + dist
                t_m1_w = t_vx + dist
                if (
                    self.slot_free(t_m1_r, "mem1")
                    and self.slot_free(t_vx, "vxm")
                    and self.slot_free(t_m1_w, "mem1")
                ):
                    sid_w = self.find_free_stream(t_m1_r, StreamDir.WEST, SLICE_MEM1, SLICE_VXM)
                    sid_e = self.find_free_stream(t_vx, StreamDir.EAST, SLICE_VXM, SLICE_MEM1)
                    if sid_w is not None and sid_e is not None:
                        self.reserve_stream(t_m1_r, StreamDir.WEST, sid_w, SLICE_MEM1, SLICE_VXM)
                        self.reserve_stream(t_vx, StreamDir.EAST, sid_e, SLICE_VXM, SLICE_MEM1)
                        self.set_slot(
                            t_m1_r,
                            "mem1",
                            MEMOp("READ", saved_u_mem1_slot, b, StreamDir.WEST, sid_w, expected_tag=saved_u_tag),
                        )
                        self.set_slot(
                            t_vx,
                            "vxm",
                            VXMOp(
                                "SWIGLU_BWD_DG_EMIT",
                                vreg_dst=dh_vreg_base + b,
                                vreg_src2=g_scratch_vreg_base + b,
                                in_dir=StreamDir.WEST,
                                in_stream=sid_w,
                                out_dir=StreamDir.EAST,
                                out_stream=sid_e,
                            ),
                        )
                        self.set_slot(t_m1_w, "mem1", MEMOp("WRITE", dst_dg_mem1_slot, b, StreamDir.EAST, sid_e))
                        last_saved_read = max(last_saved_read, t_m1_r)
                        done_cycle = max(done_cycle, t_m1_w + 1)
                        c_cursor = t_m1_r + 1
                        break
                c_cursor += 1

        return last_saved_read, done_cycle

    def schedule_online_softmax_to_mem1(
        self,
        earliest_vxm_cycle: int,
        min_mem1_write_cycle: int,
        batch_rows: int,
        score_vreg_base: int,
        dst_mem1_slot: str,
        scale: float,
        clear_state: bool,
        causal: bool,
        q_start_pos: int,
        kv_base_pos: int,
        query_positions: Optional[List[int]] = None,
        query_tree_bitmasks: Optional[List[Optional[int]]] = None,
    ) -> Tuple[int, int]:
        dist = SLICE_MEM1 - SLICE_VXM
        c_cursor = max(earliest_vxm_cycle, min_mem1_write_cycle - dist)
        vxm_done = c_cursor
        mem1_ready = c_cursor
        q_pos_list = query_positions if query_positions is not None else [q_start_pos + b for b in range(batch_rows)]

        for b in range(batch_rows):
            row_bitmask = query_tree_bitmasks[b] if query_tree_bitmasks is not None else None
            while True:
                t_vxm = c_cursor
                t_mem1 = t_vxm + dist
                if t_mem1 >= min_mem1_write_cycle and self.slot_free(t_vxm, "vxm") and self.slot_free(t_mem1, "mem1"):
                    sid = self.find_free_stream(t_vxm, StreamDir.EAST, SLICE_VXM, SLICE_MEM1)
                    if sid is not None:
                        self.reserve_stream(t_vxm, StreamDir.EAST, sid, SLICE_VXM, SLICE_MEM1)
                        self.set_slot(
                            t_vxm,
                            "vxm",
                            VXMOp(
                                "ONLINE_SOFTMAX",
                                vreg_dst=score_vreg_base + b,
                                clear=clear_state,
                                out_dir=StreamDir.EAST,
                                out_stream=sid,
                                row_idx=b,
                                scale=scale,
                                causal=causal,
                                query_pos=q_pos_list[b],
                                kv_base_pos=kv_base_pos,
                                tree_bitmask=row_bitmask,
                            ),
                        )
                        self.set_slot(t_mem1, "mem1", MEMOp("WRITE", dst_mem1_slot, b, StreamDir.EAST, sid))
                        vxm_done = max(vxm_done, t_vxm + 1)
                        mem1_ready = max(mem1_ready, t_mem1 + 1)
                        c_cursor += 1
                        break
                c_cursor += 1

        return vxm_done, mem1_ready

    def schedule_pv_online_acc(
        self,
        earliest_cycle: int,
        prob_mem1_slot: str,
        batch_rows: int,
        w_bank: int,
        out_vreg_base: int,
        clear_out: bool,
    ) -> Tuple[int, int, int]:
        dist_to_mxm = SLICE_MEM1 - SLICE_MXM
        dist_mxm_to_vxm = SLICE_VXM - SLICE_MXM
        c_cursor = earliest_cycle
        last_mem1_read = earliest_cycle
        last_mxm_issue = earliest_cycle
        vxm_done = earliest_cycle

        for b in range(batch_rows):
            while True:
                t_mem1 = c_cursor
                t_mxm = t_mem1 + dist_to_mxm
                t_mxm_inj = t_mxm + self.chip_cfg.mxm_latency - 1
                t_vxm = t_mxm_inj + dist_mxm_to_vxm

                if self.slot_free(t_mem1, "mem1") and self.slot_free(t_mxm, "mxm") and self.slot_free(t_vxm, "vxm"):
                    sid_in = self.find_free_stream(t_mem1, StreamDir.WEST, SLICE_MEM1, SLICE_MXM)
                    sid_mid = self.find_free_stream(t_mxm_inj, StreamDir.EAST, SLICE_MXM, SLICE_VXM)
                    if sid_in is not None and sid_mid is not None:
                        self.reserve_stream(t_mem1, StreamDir.WEST, sid_in, SLICE_MEM1, SLICE_MXM)
                        self.reserve_stream(t_mxm_inj, StreamDir.EAST, sid_mid, SLICE_MXM, SLICE_VXM)
                        self.set_slot(t_mem1, "mem1", MEMOp("READ", prob_mem1_slot, b, StreamDir.WEST, sid_in))
                        self.set_slot(
                            t_mxm,
                            "mxm",
                            MXMOp("MATVEC", w_bank, StreamDir.WEST, sid_in, out_dir=StreamDir.EAST, out_stream=sid_mid),
                        )
                        self.set_slot(
                            t_vxm,
                            "vxm",
                            VXMOp(
                                "ONLINE_ACC",
                                vreg_dst=out_vreg_base + b,
                                in_dir=StreamDir.EAST,
                                in_stream=sid_mid,
                                clear=clear_out,
                                row_idx=b,
                            ),
                        )
                        last_mem1_read = t_mem1
                        last_mxm_issue = t_mxm
                        vxm_done = max(vxm_done, t_vxm + 1)
                        c_cursor += 1
                        break
                c_cursor += 1

        return last_mem1_read, last_mxm_issue, vxm_done

    def schedule_online_norm_to_mem1(
        self, earliest_cycle: int, batch_rows: int, out_vreg_base: int, dst_mem1_slot: str
    ) -> int:
        c_cursor = earliest_cycle
        done_cycle = earliest_cycle
        for b in range(batch_rows):
            while True:
                t_vxm = c_cursor
                t_mem1 = t_vxm + (SLICE_MEM1 - SLICE_VXM)
                if self.slot_free(t_vxm, "vxm") and self.slot_free(t_mem1, "mem1"):
                    sid = self.find_free_stream(t_vxm, StreamDir.EAST, SLICE_VXM, SLICE_MEM1)
                    if sid is not None:
                        self.reserve_stream(t_vxm, StreamDir.EAST, sid, SLICE_VXM, SLICE_MEM1)
                        self.set_slot(
                            t_vxm,
                            "vxm",
                            VXMOp(
                                "ONLINE_NORM_EMIT",
                                vreg_dst=out_vreg_base + b,
                                out_dir=StreamDir.EAST,
                                out_stream=sid,
                                row_idx=b,
                            ),
                        )
                        self.set_slot(t_mem1, "mem1", MEMOp("WRITE", dst_mem1_slot, b, StreamDir.EAST, sid))
                        done_cycle = max(done_cycle, t_mem1 + 1)
                        c_cursor += 1
                        break
                c_cursor += 1
        return done_cycle

    def pack_bundles(self) -> List[VLIWBundle]:
        if not self.bundles:
            return []
        max_c = max(self.bundles.keys()) + 8
        program: List[VLIWBundle] = []
        for c in range(max_c):
            b_dict = self.bundles.get(c, {})
            program.append(
                VLIWBundle(
                    dma=b_dict.get("dma"),
                    mem0=b_dict.get("mem0"),
                    sxm=b_dict.get("sxm"),
                    mxm=b_dict.get("mxm"),
                    vxm=b_dict.get("vxm"),
                    mem1=b_dict.get("mem1"),
                    c2c=b_dict.get("c2c"),
                )
            )
        while len(program) > 1 and program[-1].is_nop() and program[-2].is_nop():
            program.pop()
        return program
