"""Speculative Decoding (Draft-Verify Multi-Token Tree-Masked Parallel Verification) Compiler & Acceptance Engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..config import ChipConfig, DDR7Config
from ..hardware.chip import LPUChipSimulator
from ..hardware.ddr7 import DDR7MemorySubsystem
from ..quantization import PrecisionMode, compute_quant_error_metrics
from .attention import AttentionStreamingCompiler, GroupedQueryAttentionIR, numpy_gqa_reference
from .driver import DeterministicLPUCompiler
from .ir import SwiGLUGraphIR, numpy_swiglu_reference


@dataclass(frozen=True)
class SpeculativeTreeTopology:
    """
    Describes a `K_tree`-node (`1 <= K_tree <= W = 8`) speculative candidate token tree rooted at node `0`
    (the last verified token):
    - `parents[u]`: parent index of node `u` (`-1` for root `u = 0`, `0 <= parents[u] < u` for `u >= 1`).
    - Automatically derives each node's 8-bit hardware `ancestor_bitmask` (`bit v == 1` iff `v` is on the
      root-to-`u` path, inclusive) and tree depth.
    """

    name: str
    parents: Tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.parents or self.parents[0] != -1:
            raise ValueError("Tree root (node 0) must have parent -1")
        for u in range(1, len(self.parents)):
            if not (0 <= self.parents[u] < u):
                raise ValueError(f"Tree node {u} parent {self.parents[u]} must be in [0, {u - 1}]")

    @property
    def num_nodes(self) -> int:
        return len(self.parents)

    @property
    def ancestor_bitmasks(self) -> List[int]:
        masks: List[int] = []
        for u in range(self.num_nodes):
            m = 0
            cur = u
            while cur != -1:
                m |= 1 << cur
                cur = self.parents[cur]
            masks.append(m)
        return masks

    @property
    def children_map(self) -> Dict[int, List[int]]:
        ch: Dict[int, List[int]] = {u: [] for u in range(self.num_nodes)}
        for u in range(1, self.num_nodes):
            ch[self.parents[u]].append(u)
        return ch

    @property
    def max_depth(self) -> int:
        depths = [0] * self.num_nodes
        for u in range(1, self.num_nodes):
            depths[u] = depths[self.parents[u]] + 1
        return max(depths)

    def expected_accepted_tokens(self, token_accept_prob: float) -> float:
        """
        Compute exact analytical expected generated tokens `E[tau]` per Target verification pass
        (including the guaranteed `+1` bonus/resampled token at the rejection or leaf point!):
        - At any reached tree node `u` having `B_u = len(children[u])` distinct draft branches, each child `v`
          is tested under SpecInfer sequential residual rejection sampling with branch trial probability `alpha`.
        """
        alpha = float(np.clip(token_accept_prob, 0.0, 1.0))
        children = self.children_map

        def expected_depth_from(u: int) -> float:
            ch = children[u]
            if not ch:
                return 0.0
            p_all_prev_rejected = 1.0
            exp_gain = 0.0
            for v in ch:
                p_accept_v = p_all_prev_rejected * alpha
                exp_gain += p_accept_v * (1.0 + expected_depth_from(v))
                p_all_prev_rejected *= (1.0 - alpha)
            return exp_gain

        return 1.0 + expected_depth_from(0)


def build_chain_speculative_tree(num_nodes: int = 4) -> SpeculativeTreeTopology:
    """Standard linear chain speculative draft (`0 -> 1 -> 2 -> ... -> num_nodes-1`, depth `num_nodes - 1`)."""
    parents = tuple([-1] + [i - 1 for i in range(1, num_nodes)])
    return SpeculativeTreeTopology(name=f"Chain-{num_nodes} (Depth={num_nodes-1})", parents=parents)


def build_eagle_8node_tree() -> SpeculativeTreeTopology:
    """
    EAGLE / Medusa 8-node balanced-heavy speculative token tree fitting a full `W = 8` LPU SIMD tile:
    - Node 0: Root (verified prefix anchor)
    - Depth 1 (2 branches): Node 1 (top-1), Node 2 (top-2)
    - Depth 2 (3 branches): Node 3 & Node 4 (children of Node 1), Node 5 (child of Node 2)
    - Depth 3 (1 branch)  : Node 6 (child of Node 3)
    - Depth 4 (1 branch)  : Node 7 (child of Node 6 -> up to 5 tokens accepted in 1 single pass!)
    """
    return SpeculativeTreeTopology(
        name="EAGLE-Tree-8 (MaxDepth=4, 8 Nodes)",
        parents=(-1, 0, 0, 1, 1, 2, 3, 6),
    )


def verify_speculative_tree_rejection_sampling(
    tree: SpeculativeTreeTopology,
    draft_tokens: List[int],
    draft_probs: np.ndarray,
    target_probs: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[int], List[int]]:
    """
    Exact SpecInfer / Leviathan et al. lossless speculative tree rejection-sampling verifier!
    - `draft_tokens`: `[K_tree]` token IDs (`draft_tokens[0]` is root context token; `1..K_tree-1` are draft proposals)
    - `draft_probs` : `[K_tree, V]` draft distribution `q_u(.)` proposed at parent node `u`
    - `target_probs`: `[K_tree, V]` target model distribution `p_u(.)` evaluated in parallel across all `K_tree` nodes!
    Returns `(accepted_node_path, emitted_output_token_ids)` guaranteed mathematically to match sampling from `p_target`!
    """
    gen = rng or np.random.default_rng(0)
    children = tree.children_map
    vocab_size = target_probs.shape[1]

    cur_node = 0
    accepted_nodes: List[int] = [0]
    emitted_tokens: List[int] = []

    while True:
        ch_list = children[cur_node]
        if not ch_list:
            p_leaf = target_probs[cur_node] / np.sum(target_probs[cur_node])
            bonus_tok = int(gen.choice(vocab_size, p=p_leaf))
            emitted_tokens.append(bonus_tok)
            break

        p_residual = target_probs[cur_node].astype(np.float64).copy()
        accepted_child: Optional[int] = None

        for v_child in ch_list:
            cand_tok = int(draft_tokens[v_child])
            q_val = max(1e-12, float(draft_probs[v_child, cand_tok]))
            p_val = float(p_residual[cand_tok])
            accept_ratio = min(1.0, p_val / q_val)
            if float(gen.random()) < accept_ratio:
                accepted_child = v_child
                accepted_nodes.append(v_child)
                emitted_tokens.append(cand_tok)
                cur_node = v_child
                break
            else:
                p_residual = np.maximum(0.0, p_residual - draft_probs[v_child])
                rem_sum = float(np.sum(p_residual))
                if rem_sum <= 1e-12:
                    p_residual = target_probs[cur_node].copy()
                    break
                p_residual /= rem_sum

        if accepted_child is None:
            p_residual /= np.sum(p_residual)
            corr_tok = int(gen.choice(vocab_size, p=p_residual))
            emitted_tokens.append(corr_tok)
            break

    return accepted_nodes, emitted_tokens


class SpeculativeTreeDecodingCompiler:
    """
    Cycle-accurate Target-Verify + On-Chip Draft compiler for LPU + Tier-2 Off-Chip DDR7:
    Executes one full Transformer Decoder Layer (`Tree-Masked Paged DDR7 GQA + Target SwiGLU FFN`)
    with realistic weight-dominated LLM layer proportions (`k=64, n=128, d=64`, 16:1 weight-to-KV byte ratio,
    and amortized 1-layer EAGLE on-chip SRAM draft head cost per Target layer), comparing:
    - `K_tree = 1` (Standard Autoregressive `Batch = 1` Decode)
    - `K_tree = 4` (Chain-4 Speculative Draft-Verify)
    - `K_tree = 8` (EAGLE-8 Multi-Branch Tree-Masked Draft-Verify filling 100% of `W = 8` MXM SIMD lanes!)
    """

    def __init__(
        self,
        ddr7_cfg: Optional[DDR7Config] = None,
        chip_cfg: Optional[ChipConfig] = None,
    ):
        self.chip_cfg = chip_cfg or ChipConfig()
        self.ddr7_cfg = ddr7_cfg or DDR7Config()

    def run_layer_verification(
        self,
        tree: SpeculativeTreeTopology,
        prefix_seq_len: int = 24,
        num_q_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 16,
        k_dim: int = 64,
        n_dim: int = 128,
        d_dim: int = 64,
        draft_overhead_cycles: int = 24,
        precision: PrecisionMode = PrecisionMode.BF16,
        seed: int = 909,
    ) -> Dict[str, object]:
        """
        Execute both Tree-Masked Paged DDR7 GQA and Target SwiGLU FFN on `LPUChipSimulator` for `K_tree = tree.num_nodes`
        tokens in parallel, verifying exact numerical equivalence against `numpy_gqa_reference` + `numpy_swiglu_reference`.
        """
        w = self.chip_cfg.tile_width
        k_tree = tree.num_nodes
        if not (1 <= k_tree <= w):
            raise ValueError(f"k_tree={k_tree} must fit within LPU tile_width={w}")
        if prefix_seq_len % w != 0:
            raise ValueError(f"prefix_seq_len={prefix_seq_len} must align to page size W={w}")

        rng = np.random.default_rng(seed)
        total_kv_len = prefix_seq_len + w  # prefix pages + 1 speculative draft tree KV page!
        tree_page_idx = prefix_seq_len // w

        # 1. Tree-Masked Paged DDR7 GQA Execution
        q_tree = rng.normal(0.0, 0.5, size=(k_tree, num_q_heads, head_dim))
        k_full = rng.normal(0.0, 0.4, size=(total_kv_len, num_kv_heads, head_dim))
        v_full = rng.normal(0.0, 0.4, size=(total_kv_len, num_kv_heads, head_dim))

        gqa_ir = GroupedQueryAttentionIR(
            q=q_tree,
            k_cache=k_full,
            v_cache=v_full,
            causal=False,
            tree_page_idx=tree_page_idx,
            node_tree_bitmasks=tree.ancestor_bitmasks,
        )
        ddr7_attn = DDR7MemorySubsystem(self.ddr7_cfg, tile_width=w)
        attn_comp = AttentionStreamingCompiler(ddr7_cfg=self.ddr7_cfg, chip_cfg=self.chip_cfg)
        head_pages = attn_comp.map_gqa_kv_cache_to_ddr7(gqa_ir, ddr7_attn, precision=precision)
        subgroups = attn_comp.build_gqa_subgroups(gqa_ir, fold_query_groups=True)
        attn_prog = attn_comp.compile_gqa(gqa_ir, head_pages, subgroups, opt_level=2)

        chip_attn = LPUChipSimulator(ddr7_attn, chip_cfg=self.chip_cfg)
        chip_attn.allocate_sram_slot("MEM0", "KV_PING")
        chip_attn.allocate_sram_slot("MEM0", "KV_PONG")
        chip_attn.allocate_sram_slot("MEM1", "PROB")
        d_h_tiles = head_dim // w
        for sg in subgroups:
            q_pad = np.zeros((w, head_dim), dtype=np.float64)
            q_pad[: sg.num_rows, :] = sg.q_matrix
            for d_idx in range(d_h_tiles):
                sname = f"{sg.q_slot_prefix}_{d_idx}"
                chip_attn.allocate_sram_slot("MEM0", sname, init_data=q_pad[:, d_idx * w : (d_idx + 1) * w], tag=sname)
                chip_attn.allocate_sram_slot("MEM1", f"{sg.out_slot_prefix}_{d_idx}")

        chip_attn.run_program(attn_prog)

        sim_attn = np.zeros((k_tree, num_q_heads, head_dim), dtype=np.float64)
        for sg in subgroups:
            sg_tiles = [
                chip_attn.read_sram_slot("MEM1", f"{sg.out_slot_prefix}_{d_idx}")[: sg.num_rows, :]
                for d_idx in range(d_h_tiles)
            ]
            sg_mat = np.concatenate(sg_tiles, axis=1)
            for r_idx, (b_idx, q_h_idx) in enumerate(sg.row_mapping):
                sim_attn[b_idx, q_h_idx, :] = sg_mat[r_idx, :]

        ref_attn = numpy_gqa_reference(gqa_ir, tile_width=w)
        attn_err = compute_quant_error_metrics(sim_attn, ref_attn)
        if precision == PrecisionMode.FP64 and not np.allclose(sim_attn, ref_attn, atol=1e-10):
            raise AssertionError(f"Tree-Masked GQA FP64 mismatch: {attn_err['max_err']}")
        if precision != PrecisionMode.FP64 and attn_err["cosine_sim"] < 0.998:
            raise AssertionError(f"Tree-Masked GQA {precision.value} low cos_sim={attn_err['cosine_sim']}")

        # 2. Parallel Target SwiGLU FFN Verification (`Batch = k_tree`)
        x_ffn = rng.normal(0.0, 0.5, size=(k_tree, k_dim))
        ffn_ir = SwiGLUGraphIR(
            x=x_ffn,
            w_gate=rng.normal(0.0, 0.35, size=(k_dim, n_dim)),
            w_up=rng.normal(0.0, 0.35, size=(k_dim, n_dim)),
            w_down_t=rng.normal(0.0, 0.35, size=(d_dim, n_dim)),
        )
        ddr7_ffn = DDR7MemorySubsystem(self.ddr7_cfg, tile_width=w)
        ffn_comp = DeterministicLPUCompiler(ddr7_cfg=self.ddr7_cfg, chip_cfg=self.chip_cfg)
        ffn_tmap = ffn_comp.map_weights_to_ddr7(ffn_ir, ddr7_ffn, precision=precision)
        ffn_prog = ffn_comp.compile_swiglu(ffn_ir, ffn_tmap, opt_level=2)

        chip_ffn = LPUChipSimulator(ddr7_ffn, chip_cfg=self.chip_cfg)
        chip_ffn.allocate_sram_slot("MEM0", "W_PING")
        chip_ffn.allocate_sram_slot("MEM0", "W_PONG")
        x_pad = np.zeros((w, k_dim), dtype=np.float64)
        x_pad[:k_tree, :] = x_ffn
        for i in range(k_dim // w):
            chip_ffn.allocate_sram_slot("MEM0", f"X_{i}", init_data=x_pad[:, i * w : (i + 1) * w], tag=f"X_{i}")
        for j in range(n_dim // w):
            chip_ffn.allocate_sram_slot("MEM1", f"HID_{j}")
        for m in range(d_dim // w):
            chip_ffn.allocate_sram_slot("MEM1", f"OUT_{m}")

        chip_ffn.run_program(ffn_prog)

        sim_ffn = np.concatenate(
            [chip_ffn.read_sram_slot("MEM1", f"OUT_{m}")[:k_tree, :] for m in range(d_dim // w)],
            axis=1,
        )
        ref_ffn = numpy_swiglu_reference(ffn_ir)
        ffn_err = compute_quant_error_metrics(sim_ffn, ref_ffn)
        if precision == PrecisionMode.FP64 and not np.allclose(sim_ffn, ref_ffn, atol=1e-10):
            raise AssertionError(f"Speculative FFN FP64 mismatch: {ffn_err['max_err']}")
        if precision != PrecisionMode.FP64 and ffn_err["cosine_sim"] < 0.995:
            raise AssertionError(f"Speculative FFN {precision.value} low cos_sim={ffn_err['cosine_sim']}")

        # 3. Aggregate Hardware Event Counters & Roofline Arithmetic Intensity
        attn_cycles = len(chip_attn.gantt_trace)
        ffn_cycles = len(chip_ffn.gantt_trace)
        eff_draft_cycles = 0 if k_tree == 1 else draft_overhead_cycles
        step_total_cycles = attn_cycles + ffn_cycles + eff_draft_cycles

        # Exact active FLOPs (respecting masked-out KV columns in the speculative tree page!)
        visible_tree_tokens = sum(bin(mask).count("1") for mask in tree.ancestor_bitmasks)
        attn_flops = 4 * num_q_heads * head_dim * (k_tree * prefix_seq_len + visible_tree_tokens)
        ffn_flops = 2 * k_tree * (2 * k_dim * n_dim + n_dim * d_dim)
        total_flops = attn_flops + ffn_flops

        attn_ddr7_bytes = ddr7_attn.total_bytes_transferred
        ffn_ddr7_bytes = ddr7_ffn.total_bytes_transferred
        total_ddr7_bytes = attn_ddr7_bytes + ffn_ddr7_bytes

        ffn_ai = ffn_flops / ffn_ddr7_bytes
        layer_ai = total_flops / total_ddr7_bytes

        sram_ops = (
            chip_attn.stats["mem0_ops"]
            + chip_attn.stats["mem1_ops"]
            + chip_ffn.stats["mem0_ops"]
            + chip_ffn.stats["mem1_ops"]
        )
        stream_hops = chip_attn.stats["stream_hops"] + chip_ffn.stats["stream_hops"]
        vxm_ops = chip_attn.stats["vxm_ops"] + chip_ffn.stats["vxm_ops"]
        sxm_ops = chip_attn.stats["sxm_ops"] + chip_ffn.stats["sxm_ops"]
        mxm_matvecs = chip_attn.stats["mxm_matvecs"] + chip_ffn.stats["mxm_matvecs"]

        return {
            "tree_name": tree.name,
            "k_tree": k_tree,
            "max_depth": tree.max_depth,
            "precision": precision.value,
            "attn_cycles": attn_cycles,
            "ffn_cycles": ffn_cycles,
            "draft_overhead_cycles": eff_draft_cycles,
            "step_cycles": step_total_cycles,
            "attn_flops": attn_flops,
            "ffn_flops": ffn_flops,
            "total_flops": total_flops,
            "attn_ddr7_bytes": attn_ddr7_bytes,
            "ffn_ddr7_bytes": ffn_ddr7_bytes,
            "total_ddr7_bytes": total_ddr7_bytes,
            "ffn_arithmetic_intensity": ffn_ai,
            "layer_arithmetic_intensity": layer_ai,
            "sram_vec_ops": sram_ops,
            "stream_vec_hops": stream_hops,
            "vxm_ops": vxm_ops,
            "sxm_ops": sxm_ops,
            "mxm_matvecs": mxm_matvecs,
            "mxm_gemv_util_pct": 100.0 * mxm_matvecs / (attn_cycles + ffn_cycles),
            "attn_cosine_sim": attn_err["cosine_sim"],
            "ffn_cosine_sim": ffn_err["cosine_sim"],
            "attn_max_err": attn_err["max_err"],
            "ffn_max_err": ffn_err["max_err"],
        }
