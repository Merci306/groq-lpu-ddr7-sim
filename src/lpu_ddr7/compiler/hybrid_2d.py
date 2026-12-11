"""2D Hybrid Parallelism (Intra-Board Low-Latency TP × Inter-Rack Long-Latency PP) Deterministic Compiler."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from ..config import C2CConfig, ChipConfig, DDR7Config
from ..hardware.cluster import LPUClusterSimulator
from ..isa.bundle import VLIWBundle
from ..isa.instructions import C2COp
from ..quantization import PrecisionMode
from .ir import SwiGLUGraphIR
from .layout_pass import DDR7LayoutPass
from .pipeline_parallel import MultiLayerSwiGLUIR, PipelineParallelCompiler, _ChipTimelineState
from .scheduler import CycleExactScheduler


class Hybrid2DPipelineTPCompiler:
    """
    Compiles an `L`-layer SwiGLU stack across a 2D `N = TP_intra × PP_inter` hierarchical LPU+DDR7 cluster:
    - Intra-stage Tensor Parallelism (`tp_degree` chips per board/node, ranks `[s*TP .. (s+1)*TP - 1]`):
      Executes Column/Row sharded SwiGLU + Overlapped C2C Sub-Ring All-Reduce strictly over fast intra-board C2C links.
    - Inter-stage Pipeline Parallelism (`pp_degree` stages across boards/racks):
      Streams micro-batch activations (`M` micro-batches) across the long-latency inter-rack C2C links while
      statically overlapping cross-rack optical flight latency with downstream DDR7 weight DMA prefetches.
    - Optional **Rail-Striped Cross-Rack Handoff (`rail_striped=True`)**:
      Rank `r` in Stage `s` only transmits activation tiles `m % TP == r` across its cross-rack optical fiber to
      `Stage s+1` Rank `r`, which then broadcasts them over fast intra-board C2C links—cutting cross-rack optical
      traffic by up to `TP`×!
    """

    def __init__(
        self,
        tp_degree: int,
        pp_degree: int,
        ddr7_cfg: Optional[DDR7Config] = None,
        chip_cfg: Optional[ChipConfig] = None,
        c2c_cfg: Optional[C2CConfig] = None,
    ):
        if tp_degree < 1 or pp_degree < 1:
            raise ValueError(f"Expected tp_degree >= 1 and pp_degree >= 1, got ({tp_degree}, {pp_degree})")
        self.tp_degree = tp_degree
        self.pp_degree = pp_degree
        self.num_chips = tp_degree * pp_degree
        self.chip_cfg = chip_cfg or ChipConfig()
        self.ddr7_cfg = ddr7_cfg or DDR7Config()
        self.c2c_cfg = c2c_cfg or C2CConfig()
        self.layout_pass = DDR7LayoutPass(self.chip_cfg, self.ddr7_cfg)

    def _schedule_subring_allreduce(
        self,
        states: List[_ChipTimelineState],
        stage_ranks: List[int],
        slot_prefix: str,
        d_tiles: int,
        batch_rows: int,
        out_maps: List[Dict[Tuple[int, int], int]],
    ) -> int:
        tp = len(stage_ranks)
        if tp == 1:
            return max(out_maps[0].values())

        hop_offsets: List[List[int]] = [[0] * tp for _ in range(tp)]
        for orig in range(tp):
            acc = 0
            for h in range(1, tp):
                u_g = stage_ranks[(orig + h - 1) % tp]
                v_g = stage_ranks[(orig + h) % tp]
                acc += self.c2c_cfg.link_latency(u_g, v_g)
                hop_offsets[orig][h] = acc

        all_done = 0
        for m_tile in range(d_tiles):
            slot_name = f"{slot_prefix}_{m_tile}"
            for b in range(batch_rows):
                t0 = max(out_maps[r][(m_tile, b)] for r in range(tp))
                while True:
                    ok = True
                    for r in range(tp):
                        g_r = stage_ranks[r]
                        m1_op = states[g_r].scheduler.bundles.get(t0, {}).get("mem1")
                        if not states[g_r].scheduler.slot_free(t0, "c2c") or (
                            m1_op is not None and m1_op.kind == "WRITE" and m1_op.slot == slot_name and m1_op.row == b
                        ):
                            ok = False
                            break
                    if ok:
                        for orig in range(tp):
                            for h in range(1, tp):
                                t_rx = t0 + hop_offsets[orig][h]
                                g_dst = stage_ranks[(orig + h) % tp]
                                m1_op = states[g_dst].scheduler.bundles.get(t_rx, {}).get("mem1")
                                if not states[g_dst].scheduler.slot_free(t_rx, "c2c") or (
                                    m1_op is not None and m1_op.slot == slot_name and m1_op.row == b
                                ):
                                    ok = False
                                    break
                            if not ok:
                                break
                    if ok:
                        break
                    t0 += 1

                for r in range(tp):
                    g_r = stage_ranks[r]
                    next_g = stage_ranks[(r + 1) % tp]
                    states[g_r].scheduler.set_slot(
                        t0, "c2c", C2COp(kind="SEND", slot=slot_name, row=b, bank="MEM1", dst_rank=next_g)
                    )
                for orig in range(tp):
                    for h in range(1, tp):
                        t_rx = t0 + hop_offsets[orig][h]
                        local_dst = (orig + h) % tp
                        g_dst = stage_ranks[local_dst]
                        next_g = stage_ranks[(local_dst + 1) % tp]
                        fwd = "raw" if h < tp - 1 else "none"
                        states[g_dst].scheduler.set_slot(
                            t_rx,
                            "c2c",
                            C2COp(
                                kind="RECV_ACC",
                                slot=slot_name,
                                row=b,
                                bank="MEM1",
                                forward_mode=fwd,
                                dst_rank=next_g if fwd != "none" else None,
                            ),
                        )
                        all_done = max(all_done, t_rx + 1)

        return all_done

    def _schedule_interstage_handoff(
        self,
        states: List[_ChipTimelineState],
        src_ranks: List[int],
        dst_ranks: List[int],
        src_mem1_prefix: str,
        dst_mem0_prefix: str,
        d_tiles: int,
        batch_rows: int,
        ready_cycle: int,
        dst_buf_free_cycle: int,
        rail_striped: bool,
    ) -> Tuple[int, int]:
        tp = self.tp_degree
        last_tx = ready_cycle
        max_dst_ready = ready_cycle

        if not rail_striped or tp == 1:
            for r in range(tp):
                u_g, v_g = src_ranks[r], dst_ranks[r]
                hop = self.c2c_cfg.link_latency(u_g, v_g)
                for m_tile in range(d_tiles):
                    src_slot = f"{src_mem1_prefix}_{m_tile}"
                    dst_slot = f"{dst_mem0_prefix}_{m_tile}"
                    for b in range(batch_rows):
                        c_tx = max(ready_cycle, dst_buf_free_cycle - hop)
                        while True:
                            c_rx = c_tx + hop
                            u_m1 = states[u_g].scheduler.bundles.get(c_tx, {}).get("mem1")
                            v_m0 = states[v_g].scheduler.bundles.get(c_rx, {}).get("mem0")
                            u_ok = states[u_g].scheduler.slot_free(c_tx, "c2c") and not (
                                u_m1 is not None and u_m1.kind == "WRITE" and u_m1.slot == src_slot and u_m1.row == b
                            )
                            v_ok = states[v_g].scheduler.slot_free(c_rx, "c2c") and not (
                                v_m0 is not None and v_m0.slot == dst_slot and v_m0.row == b
                            )
                            if u_ok and v_ok:
                                states[u_g].scheduler.set_slot(
                                    c_tx, "c2c", C2COp(kind="SEND", slot=src_slot, row=b, bank="MEM1", dst_rank=v_g)
                                )
                                states[v_g].scheduler.set_slot(
                                    c_rx,
                                    "c2c",
                                    C2COp(kind="RECV_WRITE", slot=dst_slot, row=b, bank="MEM0", tag=dst_slot),
                                )
                                last_tx = max(last_tx, c_tx)
                                max_dst_ready = max(max_dst_ready, c_rx + 1)
                                break
                            c_tx += 1
            return last_tx, max_dst_ready

        for m_tile in range(d_tiles):
            owner_r = m_tile % tp
            u_g = src_ranks[owner_r]
            v0_g = dst_ranks[owner_r]
            inter_hop = self.c2c_cfg.link_latency(u_g, v0_g)

            bcast_offsets = [0] * tp
            acc = inter_hop
            bcast_offsets[0] = acc
            for h in range(1, tp):
                prev_g = dst_ranks[(owner_r + h - 1) % tp]
                curr_g = dst_ranks[(owner_r + h) % tp]
                acc += self.c2c_cfg.link_latency(prev_g, curr_g)
                bcast_offsets[h] = acc

            src_slot = f"{src_mem1_prefix}_{m_tile}"
            dst_slot = f"{dst_mem0_prefix}_{m_tile}"
            for b in range(batch_rows):
                c_tx = max(ready_cycle, dst_buf_free_cycle - inter_hop)
                while True:
                    u_m1 = states[u_g].scheduler.bundles.get(c_tx, {}).get("mem1")
                    ok = states[u_g].scheduler.slot_free(c_tx, "c2c") and not (
                        u_m1 is not None and u_m1.kind == "WRITE" and u_m1.slot == src_slot and u_m1.row == b
                    )
                    if ok:
                        for h in range(tp):
                            c_rx = c_tx + bcast_offsets[h]
                            g_dst = dst_ranks[(owner_r + h) % tp]
                            v_m0 = states[g_dst].scheduler.bundles.get(c_rx, {}).get("mem0")
                            if not states[g_dst].scheduler.slot_free(c_rx, "c2c") or (
                                v_m0 is not None and v_m0.slot == dst_slot and v_m0.row == b
                            ):
                                ok = False
                                break
                    if ok:
                        states[u_g].scheduler.set_slot(
                            c_tx, "c2c", C2COp(kind="SEND", slot=src_slot, row=b, bank="MEM1", dst_rank=v0_g)
                        )
                        for h in range(tp):
                            c_rx = c_tx + bcast_offsets[h]
                            local_dst = (owner_r + h) % tp
                            g_dst = dst_ranks[local_dst]
                            next_g = dst_ranks[(local_dst + 1) % tp]
                            fwd = "raw" if h < tp - 1 else "none"
                            states[g_dst].scheduler.set_slot(
                                c_rx,
                                "c2c",
                                C2COp(
                                    kind="RECV_WRITE",
                                    slot=dst_slot,
                                    row=b,
                                    bank="MEM0",
                                    tag=dst_slot,
                                    forward_mode=fwd,
                                    dst_rank=next_g if fwd != "none" else None,
                                ),
                            )
                            max_dst_ready = max(max_dst_ready, c_rx + 1)
                        last_tx = max(last_tx, c_tx)
                        break
                    c_tx += 1

        return last_tx, max_dst_ready

    def compile_and_prepare(
        self,
        ir: MultiLayerSwiGLUIR,
        cluster: LPUClusterSimulator,
        precision: PrecisionMode = PrecisionMode.FP64,
        rail_striped: bool = True,
    ) -> Tuple[List[List[VLIWBundle]], Dict[str, object]]:
        if cluster.num_chips != self.num_chips:
            raise ValueError(f"Cluster has {cluster.num_chips} chips, expected TP*PP={self.num_chips}")
        num_layers = len(ir.layers)
        if num_layers % self.pp_degree != 0:
            raise ValueError(f"num_layers={num_layers} must be divisible by pp_degree={self.pp_degree}")

        tp, pp = self.tp_degree, self.pp_degree
        layers_per_stage = num_layers // pp
        w = self.chip_cfg.tile_width
        m_count = len(ir.microbatches)
        batch_rows, d_dim = ir.microbatches[0].shape
        d_tiles = d_dim // w
        n_full = ir.layers[0].w_gate.shape[1]
        if (n_full // w) % tp != 0:
            raise ValueError(f"Intermediate tiles {n_full // w} must be divisible by tp_degree={tp}")
        n_per_tp = n_full // tp
        n_local_tiles = n_per_tp // w

        states: List[_ChipTimelineState] = [
            _ChipTimelineState(scheduler=CycleExactScheduler(self.chip_cfg, self.ddr7_cfg))
            for _ in range(self.num_chips)
        ]
        stage_ranks: List[List[int]] = [[s * tp + r for r in range(tp)] for s in range(pp)]
        rank_layer_irs: List[List[SwiGLUGraphIR]] = [[] for _ in range(self.num_chips)]
        rank_layer_tmaps: List[List[Dict[str, List[List[str]]]]] = [[] for _ in range(self.num_chips)]

        for s in range(pp):
            for r in range(tp):
                g_rank = s * tp + r
                chip = cluster.chips[g_rank]
                chip.allocate_sram_slot("MEM0", "W_PING")
                chip.allocate_sram_slot("MEM0", "W_PONG")
                for j in range(n_local_tiles):
                    chip.allocate_sram_slot("MEM1", f"HID_{j}")

                n_lo, n_hi = r * n_per_tp, (r + 1) * n_per_tp
                tile_offset = 0
                for ll in range(layers_per_stage):
                    global_l = s * layers_per_stage + ll
                    lyr = ir.layers[global_l]
                    sub_ir = SwiGLUGraphIR(
                        x=ir.microbatches[0],
                        w_gate=lyr.w_gate[:, n_lo:n_hi].copy(),
                        w_up=lyr.w_up[:, n_lo:n_hi].copy(),
                        w_down_t=lyr.w_down_t[:, n_lo:n_hi].copy(),
                    )
                    tmap = self.layout_pass.apply(
                        sub_ir,
                        cluster.ddr7_nodes[g_rank],
                        states[g_rank].scheduler.shadow_ddr7,
                        precision=precision,
                        prefix=f"S{s}_R{r}_L{ll}_",
                        base_tile_seq=tile_offset,
                    )
                    tile_offset += (d_tiles * n_local_tiles * 3) + 4
                    rank_layer_irs[g_rank].append(sub_ir)
                    rank_layer_tmaps[g_rank].append(tmap)

        for mb_idx, x_mb in enumerate(ir.microbatches):
            x_pad = np.zeros((w, d_dim), dtype=np.float64)
            x_pad[:batch_rows, :] = x_mb
            for i in range(d_tiles):
                sname = f"X_IN_MB{mb_idx}_{i}"
                for g0 in stage_ranks[0]:
                    cluster.chips[g0].allocate_sram_slot(
                        "MEM0", sname, init_data=x_pad[:, i * w : (i + 1) * w], tag=sname
                    )
                for gp in stage_ranks[pp - 1]:
                    cluster.chips[gp].allocate_sram_slot("MEM1", f"FINAL_OUT_MB{mb_idx}_{i}")

        helper_pp = PipelineParallelCompiler(1, self.ddr7_cfg, self.chip_cfg, self.c2c_cfg)
        fwd_ready: Dict[Tuple[int, int], int] = {(0, mb): 0 for mb in range(m_count)}
        x_pp_free: Dict[Tuple[int, int], int] = {}
        stg_out_pp_free: Dict[Tuple[int, int], int] = {}
        mb_done_cycles: List[int] = [0] * m_count

        for mb in range(m_count):
            buf_p = mb % 2
            for s in range(pp):
                s_ranks = stage_ranks[s]
                cur_bank = "MEM0"
                cur_pref = f"X_IN_MB{mb}" if s == 0 else f"X_PP{buf_p}"
                cur_tag = cur_pref
                cur_ready = fwd_ready[(s, mb)]
                stage_first_layer_last_read = cur_ready

                for ll in range(layers_per_stage):
                    is_final = (s == pp - 1) and (ll == layers_per_stage - 1)
                    if is_final:
                        out_pref = f"FINAL_OUT_MB{mb}"
                    elif ll == layers_per_stage - 1:
                        out_pref = f"STG_OUT_PP{buf_p}"
                        cur_ready = max(cur_ready, stg_out_pp_free.get((s, buf_p), 0))
                    else:
                        out_pref = f"HYB_ACT_L{ll}_PP{buf_p}"

                    out_maps = []
                    for g_rank in s_ranks:
                        _, last_r, o_map = helper_pp._schedule_single_layer_fwd(
                            st=states[g_rank],
                            lyr=rank_layer_irs[g_rank][ll],
                            tmap=rank_layer_tmaps[g_rank][ll],
                            batch_rows=batch_rows,
                            act_bank=cur_bank,
                            act_slot_prefix=cur_pref,
                            act_tag_prefix=cur_tag,
                            act_ready_cycle=cur_ready,
                            out_mem1_prefix=out_pref,
                        )
                        if ll == 0:
                            stage_first_layer_last_read = max(stage_first_layer_last_read, last_r)
                        out_maps.append(o_map)

                    cur_ready = self._schedule_subring_allreduce(
                        states=states,
                        stage_ranks=s_ranks,
                        slot_prefix=out_pref,
                        d_tiles=d_tiles,
                        batch_rows=batch_rows,
                        out_maps=out_maps,
                    )
                    cur_bank = "MEM1"
                    cur_pref = out_pref
                    cur_tag = None

                if s > 0:
                    x_pp_free[(s, buf_p)] = stage_first_layer_last_read + 1

                if s < pp - 1:
                    last_tx_c, dst_rdy = self._schedule_interstage_handoff(
                        states=states,
                        src_ranks=s_ranks,
                        dst_ranks=stage_ranks[s + 1],
                        src_mem1_prefix=f"STG_OUT_PP{buf_p}",
                        dst_mem0_prefix=f"X_PP{buf_p}",
                        d_tiles=d_tiles,
                        batch_rows=batch_rows,
                        ready_cycle=cur_ready,
                        dst_buf_free_cycle=x_pp_free.get((s + 1, buf_p), 0),
                        rail_striped=rail_striped,
                    )
                    stg_out_pp_free[(s, buf_p)] = last_tx_c + 1
                    fwd_ready[(s + 1, mb)] = dst_rdy
                else:
                    mb_done_cycles[mb] = cur_ready

        programs = [st.scheduler.pack_bundles() for st in states]
        total_cycles = max(len(p) for p in programs)
        return programs, {
            "tp_degree": tp,
            "pp_degree": pp,
            "num_chips": self.num_chips,
            "rail_striped": rail_striped,
            "total_cycles": total_cycles,
            "first_microbatch_latency_cycles": mb_done_cycles[0],
            "microbatch_completion_cycles": mb_done_cycles,
        }
