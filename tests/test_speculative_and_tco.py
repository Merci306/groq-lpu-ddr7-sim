"""Unit tests for Tree-Masked Speculative Decoding & LPU+DDR7 Energy / TCO Roofline Evaluation."""

from __future__ import annotations

import unittest
import numpy as np

from lpu_ddr7.compiler.attention import AttentionStreamingCompiler, GroupedQueryAttentionIR, numpy_gqa_reference
from lpu_ddr7.compiler.speculative_decoding import (
    SpeculativeTreeDecodingCompiler,
    SpeculativeTreeTopology,
    build_chain_speculative_tree,
    build_eagle_8node_tree,
    verify_speculative_tree_rejection_sampling,
)
from lpu_ddr7.config import ChipConfig, DDR7Config
from lpu_ddr7.hardware.chip import LPUChipSimulator
from lpu_ddr7.hardware.ddr7 import DDR7MemorySubsystem
from lpu_ddr7.profiler import run_speculative_and_tco_roofline_benchmark
from lpu_ddr7.quantization import PrecisionMode


class TestSpeculativeTreeAndEnergyTCO(unittest.TestCase):
    def test_tree_masked_gqa_exact_fp64_and_sibling_branch_isolation(self) -> None:
        """
        Hardware 8-bit `tree_bitmask` in VXM:ONLINE_SOFTMAX must match `numpy_gqa_reference` to < 1e-10 in FP64,
        AND mutating sibling branch KV states (e.g. Node 2 & Node 5) must have ZERO effect on Node 1's subtree (`1,3,4,6,7`)!
        """
        tree = build_eagle_8node_tree()
        self.assertEqual(tree.ancestor_bitmasks[0], 0b00000001)
        self.assertEqual(tree.ancestor_bitmasks[2], 0b00000101)  # Root 0 + Node 2
        self.assertEqual(tree.ancestor_bitmasks[7], 0b11001011)  # Path 0 -> 1 -> 3 -> 6 -> 7

        comp = SpeculativeTreeDecodingCompiler()
        m_fp64 = comp.run_layer_verification(tree, prefix_seq_len=24, precision=PrecisionMode.FP64)
        self.assertLess(float(m_fp64["attn_max_err"]), 1e-10)
        self.assertLess(float(m_fp64["ffn_max_err"]), 1e-10)

        # Explicitly verify sibling isolation on hardware: perturb KV entries of Branch-B (nodes 2 & 5)
        rng = np.random.default_rng(777)
        q = rng.normal(0.0, 0.5, size=(8, 4, 16))
        k_a = rng.normal(0.0, 0.4, size=(24, 2, 16))
        v_a = rng.normal(0.0, 0.4, size=(24, 2, 16))
        k_b = k_a.copy()
        v_b = v_a.copy()
        # Perturb draft page (page 2, indices 16..23) at sibling branch columns 2 and 5 massively!
        k_b[16 + 2, :, :] += 50.0
        k_b[16 + 5, :, :] -= 50.0
        v_b[16 + 2, :, :] += 100.0
        v_b[16 + 5, :, :] -= 100.0

        outputs = []
        for k_mat, v_mat in ((k_a, v_a), (k_b, v_b)):
            ir = GroupedQueryAttentionIR(
                q=q, k_cache=k_mat, v_cache=v_mat, tree_page_idx=2, node_tree_bitmasks=tree.ancestor_bitmasks
            )
            ddr7 = DDR7MemorySubsystem(DDR7Config(), tile_width=8)
            ac = AttentionStreamingCompiler(DDR7Config(), ChipConfig())
            pages = ac.map_gqa_kv_cache_to_ddr7(ir, ddr7, precision=PrecisionMode.FP64)
            sgs = ac.build_gqa_subgroups(ir, fold_query_groups=True)
            prog = ac.compile_gqa(ir, pages, sgs, opt_level=2)
            chip = LPUChipSimulator(ddr7, ChipConfig())
            chip.allocate_sram_slot("MEM0", "KV_PING")
            chip.allocate_sram_slot("MEM0", "KV_PONG")
            chip.allocate_sram_slot("MEM1", "PROB")
            for sg in sgs:
                q_pad = np.zeros((8, 16), dtype=np.float64)
                q_pad[: sg.num_rows, :] = sg.q_matrix
                for d_i in range(2):
                    sn = f"{sg.q_slot_prefix}_{d_i}"
                    chip.allocate_sram_slot("MEM0", sn, init_data=q_pad[:, d_i * 8 : (d_i + 1) * 8], tag=sn)
                    chip.allocate_sram_slot("MEM1", f"{sg.out_slot_prefix}_{d_i}")
            chip.run_program(prog)
            sim_o = np.zeros((8, 4, 16), dtype=np.float64)
            for sg in sgs:
                mat = np.concatenate(
                    [chip.read_sram_slot("MEM1", f"{sg.out_slot_prefix}_{d_i}")[: sg.num_rows, :] for d_i in range(2)],
                    axis=1,
                )
                for r_i, (b_i, q_i) in enumerate(sg.row_mapping):
                    sim_o[b_i, q_i, :] = mat[r_i, :]
            self.assertTrue(np.allclose(sim_o, numpy_gqa_reference(ir), atol=1e-10))
            outputs.append(sim_o)

        # Nodes 0, 1, 3, 4, 6, 7 belong to Root / Branch-A and MUST be bit-for-bit invariant to Branch-B KV changes!
        for isolated_node in (0, 1, 3, 4, 6, 7):
            self.assertTrue(np.allclose(outputs[0][isolated_node], outputs[1][isolated_node], atol=1e-13))
        # Nodes 2 and 5 DO attend to Branch-B and therefore MUST change!
        self.assertFalse(np.allclose(outputs[0][2], outputs[1][2], atol=1e-3))
        self.assertFalse(np.allclose(outputs[0][5], outputs[1][5], atol=1e-3))

    def test_specinfer_lossless_tree_rejection_sampling_and_branch_advantage(self) -> None:
        """
        Verify multi-branch EAGLE-8 tree yields strictly higher expected accepted tokens than linear Chain-4,
        and lossless rejection sampling matches target token distribution `p_target` on root step (`TVD < 0.03`).
        """
        chain4 = build_chain_speculative_tree(4)
        eagle8 = build_eagle_8node_tree()
        self.assertGreater(eagle8.expected_accepted_tokens(0.75), chain4.expected_accepted_tokens(0.75) + 0.45)

        # Statistical lossless distribution check on a 2-branch root tree (`parents=(-1, 0, 0)`), vocab V=4
        small_tree = SpeculativeTreeTopology(name="TwoBranchRoot", parents=(-1, 0, 0))
        p_target_root = np.array([0.10, 0.45, 0.30, 0.15], dtype=np.float64)
        q_draft_b1 = np.array([0.25, 0.50, 0.15, 0.10], dtype=np.float64)
        q_draft_b2 = np.array([0.20, 0.15, 0.45, 0.20], dtype=np.float64)

        rng = np.random.default_rng(2029)
        counts = np.zeros(4, dtype=np.float64)
        trials = 6000
        target_probs = np.tile(p_target_root, (3, 1))
        draft_probs = np.stack([p_target_root, q_draft_b1, q_draft_b2], axis=0)

        for _ in range(trials):
            t1 = int(rng.choice(4, p=q_draft_b1))
            t2 = int(rng.choice(4, p=q_draft_b2))
            _, emitted = verify_speculative_tree_rejection_sampling(
                small_tree, [0, t1, t2], draft_probs, target_probs, rng=rng
            )
            counts[emitted[0]] += 1.0

        emp_dist = counts / trials
        tvd = 0.5 * float(np.sum(np.abs(emp_dist - p_target_root)))
        self.assertLess(tvd, 0.03)

    def test_arithmetic_intensity_jump_and_energy_tco_reduction(self) -> None:
        """
        Speculative Tree-8 must boost FFN Arithmetic Intensity by exact 8.0x (16.0x with FP8),
        full-layer AI by > 7.0x (> 14.5x with FP8), and cut per-token energy (mJ/tok) & $/1M-token TCO by > 3.4x!
        """
        rows = run_speculative_and_tco_roofline_benchmark(token_accept_prob=0.78, prefix_seq_len=24)
        ar_bf16 = rows[0]
        tree8_bf16 = rows[3]
        tree8_fp8 = rows[4]

        # Exact 8.0x FFN AI jump (BF16 -> BF16 Tree-8) and 16.0x FFN AI jump (BF16 -> FP8 Tree-8)!
        self.assertAlmostEqual(
            float(tree8_bf16["ffn_arithmetic_intensity"]) / float(ar_bf16["ffn_arithmetic_intensity"]),
            8.0,
            places=5,
        )
        self.assertAlmostEqual(
            float(tree8_fp8["ffn_arithmetic_intensity"]) / float(ar_bf16["ffn_arithmetic_intensity"]),
            16.0,
            places=5,
        )
        self.assertGreater(
            float(tree8_bf16["layer_arithmetic_intensity"]) / float(ar_bf16["layer_arithmetic_intensity"]),
            7.0,
        )
        self.assertGreater(
            float(tree8_fp8["layer_arithmetic_intensity"]) / float(ar_bf16["layer_arithmetic_intensity"]),
            14.5,
        )

        # > 3.4x token speedup, > 3.8x energy reduction, and > 3.4x $/1M-token TCO reduction!
        self.assertGreater(float(tree8_fp8["token_speedup_vs_ar_bf16"]), 3.4)
        self.assertGreater(
            float(ar_bf16["energy_per_token_mj"]) / float(tree8_fp8["energy_per_token_mj"]),
            3.8,
        )
        self.assertGreater(
            float(ar_bf16["total_tco_usd_per_1m_tokens"]) / float(tree8_fp8["total_tco_usd_per_1m_tokens"]),
            3.4,
        )


if __name__ == "__main__":
    unittest.main()
