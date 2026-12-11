"""Unit tests for BF16/FP8_E4M3/INT8 codecs, SXM/VXM online dequantization, and DDR7 bandwidth knee."""

import unittest
import numpy as np

from lpu_ddr7.config import DDR7Config
from lpu_ddr7.hardware.chip import LPUChipSimulator
from lpu_ddr7.hardware.ddr7 import DDR7MemorySubsystem
from lpu_ddr7.isa.bundle import VLIWBundle
from lpu_ddr7.isa.instructions import MEMOp, MXMOp, StreamDir, VXMOp
from lpu_ddr7.profiler.trace import (
    run_ddr7_bandwidth_knee_sweep,
    run_gqa_kv_workload,
    run_swiglu_workload,
)
from lpu_ddr7.quantization import PrecisionMode, compute_quant_error_metrics, quantize_tile


class TestQuantizationAndDDR7BandwidthKnee(unittest.TestCase):
    def test_fp8_e4m3_and_int8_codec_fidelity(self) -> None:
        rng = np.random.default_rng(99)
        mat = rng.normal(0.0, 0.4, size=(8, 8))

        p_bf16 = quantize_tile(mat, PrecisionMode.BF16)
        p_fp8 = quantize_tile(mat, PrecisionMode.FP8_E4M3)
        p_int8 = quantize_tile(mat, PrecisionMode.INT8)

        self.assertEqual(p_bf16.bytes_per_elem, 2)
        self.assertEqual(p_fp8.bytes_per_elem, 1)
        self.assertEqual(p_int8.bytes_per_elem, 1)

        self.assertLessEqual(float(np.max(np.abs(p_int8.q_grid))), 127.0)
        self.assertLessEqual(float(np.max(np.abs(p_fp8.q_grid))), 448.0)

        err_fp8 = compute_quant_error_metrics(p_fp8.q_grid * p_fp8.dequant_scale, mat)
        err_int8 = compute_quant_error_metrics(p_int8.q_grid * p_int8.dequant_scale, mat)
        self.assertGreater(err_fp8["cosine_sim"], 0.998)
        self.assertGreater(err_int8["cosine_sim"], 0.999)

    def test_sxm_online_dequant_swiglu_and_gqa_accuracy_and_2x_ai(self) -> None:
        m_bf16, _, _ = run_gqa_kv_workload(
            batch_size=1, num_q_heads=8, num_kv_heads=2, seq_len=64, head_dim=16, precision=PrecisionMode.BF16
        )
        m_fp8, chip_fp8, _ = run_gqa_kv_workload(
            batch_size=1, num_q_heads=8, num_kv_heads=2, seq_len=64, head_dim=16, precision=PrecisionMode.FP8_E4M3
        )
        m_int8, _, _ = run_gqa_kv_workload(
            batch_size=1, num_q_heads=8, num_kv_heads=2, seq_len=64, head_dim=16, precision=PrecisionMode.INT8
        )

        # FP8 and INT8 halve DDR7 bytes (8192B -> 4096B) and double Arithmetic Intensity (4.0 -> 8.0 FLOP/B)
        self.assertEqual(int(m_bf16["ddr7_bytes"]), 2 * int(m_fp8["ddr7_bytes"]))
        self.assertEqual(int(m_bf16["ddr7_bytes"]), 2 * int(m_int8["ddr7_bytes"]))
        self.assertAlmostEqual(float(m_bf16["arithmetic_intensity"]), 4.0, places=5)
        self.assertAlmostEqual(float(m_fp8["arithmetic_intensity"]), 8.0, places=5)
        self.assertGreater(float(m_fp8["cosine_sim"]), 0.999)
        self.assertGreater(float(m_int8["cosine_sim"]), 0.9995)

        # Verify SXM actually executed DEQUANT_ROUTE ('D') and TRANSPOSE_EMIT+DQ ('d') in hardware trace
        sxm_symbols = {row["SXM"] for row in chip_fp8.gantt_trace}
        self.assertIn("D", sxm_symbols)
        self.assertIn("d", sxm_symbols)

        # Verify 3-matmul gated SwiGLU under FP8 E4M3 (3-bit mantissa) and INT8 (7-bit magnitude)
        sw_fp8, _, _ = run_swiglu_workload(batch_size=4, opt_level=2, precision=PrecisionMode.FP8_E4M3)
        sw_int8, _, _ = run_swiglu_workload(batch_size=4, opt_level=2, precision=PrecisionMode.INT8)
        self.assertGreater(float(sw_fp8["cosine_sim"]), 0.997)
        self.assertGreater(float(sw_int8["cosine_sim"]), 0.999)
        self.assertGreater(float(sw_int8["cosine_sim"]), float(sw_fp8["cosine_sim"]))

    def test_vxm_post_gemv_int8_x_int8_online_dequantization(self) -> None:
        rng = np.random.default_rng(11)
        x_f = rng.normal(0.0, 0.6, size=(1, 8))
        w_f = rng.normal(0.0, 0.5, size=(8, 8))

        px = quantize_tile(np.vstack([x_f] + [np.zeros((1, 8))] * 7), PrecisionMode.INT8)
        pw = quantize_tile(w_f, PrecisionMode.INT8)

        chip = LPUChipSimulator(DDR7MemorySubsystem(DDR7Config()))
        chip.allocate_sram_slot("MEM0", "X_Q", init_data=px.q_grid, tag="X_Q")
        chip.mxm.weight_banks[0][:, :] = pw.q_grid

        combined_scale = px.dequant_scale * pw.dequant_scale
        prog = [
            VLIWBundle(mem0=MEMOp("READ", "X_Q", 0, StreamDir.EAST, 0, expected_tag="X_Q")),
            VLIWBundle(),
            VLIWBundle(mxm=MXMOp("MATVEC", 0, StreamDir.EAST, 0, out_dir=StreamDir.EAST, out_stream=0)),
            VLIWBundle(),
            VLIWBundle(),
            VLIWBundle(
                vxm=VXMOp(
                    "ACC",
                    vreg_dst=0,
                    in_dir=StreamDir.EAST,
                    in_stream=0,
                    clear=True,
                    out_dir=StreamDir.EAST,
                    out_stream=0,
                    dequant_scale=combined_scale,
                )
            ),
            VLIWBundle(mem1=MEMOp("WRITE", "OUT_DQ", 0, StreamDir.EAST, 0)),
        ]
        chip.allocate_sram_slot("MEM1", "OUT_DQ")
        chip.run_program(prog)

        sim_y = chip.read_sram_slot("MEM1", "OUT_DQ")[0]
        ref_y = (x_f @ w_f)[0]
        err = compute_quant_error_metrics(sim_y, ref_y)
        self.assertGreater(err["cosine_sim"], 0.9995)

    def test_ddr7_bandwidth_ridge_point_transition(self) -> None:
        sweep = run_ddr7_bandwidth_knee_sweep(burst_gaps=(1, 4, 8))
        sp_high_bw = float(sweep[0]["fp8_speedup_vs_bf16"])
        sp_mid_bw = float(sweep[1]["fp8_speedup_vs_bf16"])
        sp_low_bw = float(sweep[2]["fp8_speedup_vs_bf16"])

        self.assertLess(sp_high_bw, 1.20)
        self.assertGreater(sp_mid_bw, sp_high_bw + 0.15)
        self.assertGreater(sp_low_bw, 1.65)


if __name__ == "__main__":
    unittest.main()
