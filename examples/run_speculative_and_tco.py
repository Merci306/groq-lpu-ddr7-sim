#!/usr/bin/env python3
"""Run Tree-Masked Speculative Decoding & LPU+DDR7 Silicon Energy / TCO Roofline benchmarks."""

from lpu_ddr7.cli import cmd_bench
from lpu_ddr7.compiler.speculative_decoding import build_chain_speculative_tree, build_eagle_8node_tree


def main() -> None:
    eagle = build_eagle_8node_tree()
    chain = build_chain_speculative_tree(4)
    print(f"EAGLE-8 Ancestor Bitmasks : {[bin(m) for m in eagle.ancestor_bitmasks]}")
    print(
        f"Expected Accepted Tokens (@ alpha=0.78): Chain-4 = {chain.expected_accepted_tokens(0.78):.2f} tok/pass vs "
        f"EAGLE-Tree-8 = {eagle.expected_accepted_tokens(0.78):.2f} tok/pass"
    )
    cmd_bench("spec")


if __name__ == "__main__":
    main()
