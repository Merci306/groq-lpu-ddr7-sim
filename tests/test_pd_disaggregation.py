"""Unit tests for Prefill-Decode (PD) Disaggregated Cluster Scheduling & Zero-FIFO C2C KV-Cache Bridge."""

from __future__ import annotations

import unittest
import numpy as np

from lpu_ddr7.compiler.pd_disaggregation import PDDisaggregatedScheduler, PDServingWorkloadSpec
from lpu_ddr7.profiler import run_pd_disaggregation_benchmark
from lpu_ddr7.quantization import PrecisionMode


class TestPrefillDecodeDisaggregation(unittest.TestCase):
    def test_zero_fifo_c2c_kv_cache_migration_fp64_and_2x_fp8_compression(self) -> None:
        """
        Zero-FIFO C2C KV-Cache page transfer from Rank 0 (Prefill) -> Rank 1 (Decode) must deliver exact FP64
        tensors, while FP8_E4M3 2-row flit packing (`SEND_PACK2_8BIT`) cuts C2C bytes & packets by exact 2.0x.
        """
        rng = np.random.default_rng(314)
        k_src = rng.normal(0.0, 0.4, size=(32, 2, 16))
        v_src = rng.normal(0.0, 0.4, size=(32, 2, 16))
        sched = PDDisaggregatedScheduler()

        _, cl_fp64, recs_fp64, info_fp64 = sched.compile_c2c_kv_migration(k_src, v_src, PrecisionMode.FP64)
        _, _, _, info_fp8 = sched.compile_c2c_kv_migration(k_src, v_src, PrecisionMode.FP8_E4M3)

        # Verify exact FP64 KV arrival on Rank 1 MEM0
        first_slot, p0, h0, sc0 = recs_fp64[0]
        arrived_tile = cl_fp64.chips[1].read_sram_slot("MEM0", first_slot) * sc0
        self.assertTrue(np.allclose(arrived_tile, k_src[0:8, 0, 0:8], atol=1e-12))

        # Exact 2.0x C2C byte & packet savings with FP8 2-row SerDes packing
        self.assertEqual(info_fp64["kv_migration_bytes"], info_fp8["kv_migration_bytes"] * 2)
        self.assertEqual(info_fp64["kv_migration_packets"], info_fp8["kv_migration_packets"] * 2)

    def test_pd_disaggregation_eliminates_colocated_tpot_tail_spike(self) -> None:
        """
        Under concurrent Prefill (Seq=64) + Decode stream, PD Disaggregation must eliminate Colocated
        Head-of-Line TPOT SLA violations (> 2.5x lower Max TPOT) while maintaining > 0.999 Decode GQA cosine similarity.
        """
        spec = PDServingWorkloadSpec(prefill_seq_len=64, decode_context_len=64, num_decode_steps=4, tpot_sla_cycles=1800)
        res = run_pd_disaggregation_benchmark(hop_latency=12, spec=spec)

        bf16_eval = res["bf16_bridge"]
        fp8_eval = res["fp8_bridge"]

        self.assertGreater(float(bf16_eval["decode_cosine_sim"]), 0.9999)
        self.assertGreater(float(fp8_eval["decode_cosine_sim"]), 0.999)

        # Colocated cluster suffers SLA violation from Prefill blocking Decode; Disaggregated has ZERO violations!
        self.assertGreaterEqual(int(bf16_eval["colocated"]["sla_violations"]), 1)
        self.assertEqual(int(bf16_eval["disaggregated"]["sla_violations"]), 0)
        self.assertEqual(int(fp8_eval["disaggregated"]["sla_violations"]), 0)
        self.assertGreater(float(fp8_eval["tail_tpot_reduction_x"]), 2.5)

        # FP8 C2C KV Bridge achieves lower TTFT and half the C2C KV bytes vs BF16 C2C KV Bridge
        self.assertEqual(int(bf16_eval["kv_migration_bytes"]), int(fp8_eval["kv_migration_bytes"]) * 2)
        self.assertLess(
            int(fp8_eval["disaggregated"]["ttft_cycles"]),
            int(bf16_eval["disaggregated"]["ttft_cycles"]),
        )


if __name__ == "__main__":
    unittest.main()
