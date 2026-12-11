"""Unit tests for Multi-Chip Deterministic C2C Ring hazards and Tensor Parallel All-Reduce schedules."""

import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from lpu_ddr7.config import C2CConfig
from lpu_ddr7.errors import C2CLinkHazardError
from lpu_ddr7.hardware.cluster import LPUClusterSimulator
from lpu_ddr7.isa.bundle import VLIWBundle
from lpu_ddr7.isa.instructions import C2COp
from lpu_ddr7.profiler.trace import export_cluster_perfetto_trace, run_tp_swiglu_workload
from lpu_ddr7.quantization import PrecisionMode


class TestC2CAndTensorParallel(unittest.TestCase):
    def test_zero_fifo_c2c_empty_rx_and_dropped_packet_hazards(self) -> None:
        cluster = LPUClusterSimulator(num_chips=2, c2c_cfg=C2CConfig(hop_latency=4))
        for chip in cluster.chips:
            chip.allocate_sram_slot("MEM1", "BUF", init_data=np.ones((8, 8)))

        # 1. Premature RX read at cycle 3 (1 cycle before hop_latency=4 arrival!) must raise C2CLinkHazardError
        premature_prog = [
            VLIWBundle(c2c=C2COp("SEND", "BUF", 0)),
            VLIWBundle(),
            VLIWBundle(),
            VLIWBundle(c2c=C2COp("RECV_ACC", "BUF", 0)),
        ]
        with self.assertRaises(C2CLinkHazardError):
            cluster.run_spmd_program(premature_prog)

        # 2. Unconsumed arriving packet at cycle 4 (no RX FIFO!) must ALSO raise C2CLinkHazardError
        dropped_prog = [VLIWBundle(c2c=C2COp("SEND", "BUF", 0))] + [VLIWBundle() for _ in range(5)]
        with self.assertRaises(C2CLinkHazardError):
            cluster.run_spmd_program(dropped_prog)

    def test_tp_1_2_4_8_strong_scaling_and_exact_fp64_equivalence(self) -> None:
        m1, _, _ = run_tp_swiglu_workload(tp_degree=1, batch_size=1, precision=PrecisionMode.FP64)
        m2, _, _ = run_tp_swiglu_workload(tp_degree=2, batch_size=1, precision=PrecisionMode.FP64)
        m4, _, _ = run_tp_swiglu_workload(tp_degree=4, batch_size=1, precision=PrecisionMode.FP64)
        m8, _, _ = run_tp_swiglu_workload(tp_degree=8, batch_size=1, precision=PrecisionMode.FP64)

        for m in (m1, m2, m4, m8):
            self.assertLess(float(m["max_err"]), 1e-12)

        # Per-chip DDR7 weight traffic divides strictly by TP (1 -> 1/2 -> 1/4 -> 1/8)
        self.assertEqual(int(m1["per_chip_ddr7_bytes"]), 2 * int(m2["per_chip_ddr7_bytes"]))
        self.assertEqual(int(m1["per_chip_ddr7_bytes"]), 4 * int(m4["per_chip_ddr7_bytes"]))
        self.assertEqual(int(m1["per_chip_ddr7_bytes"]), 8 * int(m8["per_chip_ddr7_bytes"]))

        # Total execution cycles decrease monotonically from TP=1 -> TP=2 -> TP=4 -> TP=8
        self.assertGreater(int(m1["cycles"]), int(m2["cycles"]))
        self.assertGreater(int(m2["cycles"]), int(m4["cycles"]))
        self.assertGreater(int(m4["cycles"]), int(m8["cycles"]))

    def test_compute_communication_overlap_beats_blocking_allreduce(self) -> None:
        m_block, _, _ = run_tp_swiglu_workload(
            tp_degree=4, batch_size=1, allreduce_mode="ring_stream_blocking", precision=PrecisionMode.FP64
        )
        m_ovlp, _, _ = run_tp_swiglu_workload(
            tp_degree=4, batch_size=1, allreduce_mode="ring_stream_overlap", precision=PrecisionMode.FP64
        )
        self.assertLess(float(m_block["max_err"]), 1e-12)
        self.assertLess(float(m_ovlp["max_err"]), 1e-12)
        self.assertLess(int(m_ovlp["cycles"]), int(m_block["cycles"]))
        self.assertLess(int(m_ovlp["exposed_c2c_cycles"]), int(m_block["exposed_c2c_cycles"]))

    def test_bandwidth_optimal_reduce_scatter_allgather_saves_4x_c2c_bytes_at_tp8(self) -> None:
        m_bcast, _, _ = run_tp_swiglu_workload(
            tp_degree=8, batch_size=8, allreduce_mode="ring_stream_overlap", precision=PrecisionMode.FP64
        )
        m_rs_ag, _, _ = run_tp_swiglu_workload(
            tp_degree=8, batch_size=8, allreduce_mode="ring_rs_ag", precision=PrecisionMode.FP64
        )
        self.assertLess(float(m_rs_ag["max_err"]), 1e-12)
        # At TP=8: Broadcast ring sends 7*M per link, while 2-Phase RS+AG sends 2*(7/8)*M = (7/4)*M -> exact 4x C2C byte savings!
        self.assertEqual(int(m_bcast["per_link_c2c_bytes"]), 4 * int(m_rs_ag["per_link_c2c_bytes"]))
        self.assertLess(int(m_rs_ag["cycles"]), int(m_bcast["cycles"]))

    def test_tp4_fp8_quantized_cluster_and_perfetto_export(self) -> None:
        m_fp8, cluster, _ = run_tp_swiglu_workload(
            tp_degree=4, batch_size=2, precision=PrecisionMode.FP8_E4M3, allreduce_mode="ring_stream_overlap"
        )
        self.assertGreater(float(m_fp8["cosine_sim"]), 0.997)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = export_cluster_perfetto_trace(cluster, Path(tmpdir) / "cluster_tp4.json")
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            c2c_ev = [e for e in payload["traceEvents"] if e.get("cat") == "C2C"]
            self.assertGreater(len(c2c_ev), 20)


if __name__ == "__main__":
    unittest.main()
