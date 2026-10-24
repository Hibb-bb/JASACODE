#!/usr/bin/env python3
"""
Summarize the two-graph (complementary pair) fixed-structure evals across seeds.

Writes, under --output-dir:
  comp_summary_avg_{N}nodes.csv       node-averaged TV, mean/std across seeds
  comp_summary_per_node_{N}nodes.csv  per-node TV, mean/std across seeds, with
                                      true / naive parent-set sizes
"""
import argparse
from pathlib import Path

import pandas as pd

from data import get_complementary_pair_names, get_complementary_pair_templates


METHODS = [
    ("tv_model", "Transformer"),
    ("tv_naive", "Naive"),
    ("tv_bayes", "Bayes"),
]
TV_COLS = [c for c, _ in METHODS]


def get_args():
    p = argparse.ArgumentParser(
        description="Tables for the two-graph (complementary pair) evals",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--eval-root", required=True,
                   help="Directory containing {prefix}_seed{seed}_{suffix}_eval/fixed_structures")
    p.add_argument("--run-prefix", default="comp")
    p.add_argument("--run-suffix", default="10nodes_ctx500")
    p.add_argument("--num-nodes", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs="+", default=[1111, 2222, 3333])
    p.add_argument("--context-lens", type=int, nargs="+", default=[1, 10, 20, 50, 100, 200, 500],
                   help="Context lengths printed in the node-averaged table")
    p.add_argument("--node-context-lens", type=int, nargs="+", default=[100, 500],
                   help="Context lengths printed in the per-node table")
    p.add_argument("--output-dir", default=None, help="Defaults to --eval-root")
    return p.parse_args()


def parent_set_sizes(num_nodes: int) -> pd.DataFrame:
    templates = get_complementary_pair_templates(num_nodes)
    rows = []
    for name, tpl in zip(get_complementary_pair_names(), templates):
        for t in range(num_nodes):
            rows.append({
                "structure": name,
                "target_index": t,
                "n_true_parents": int(tpl.parent_idx[t].size),
                "n_naive_parents": t,
            })
    return pd.DataFrame(rows)


def load_per_seed(args, structure: str) -> pd.DataFrame:
    """Mean TV over episodes for each (seed, context_len, target_index)."""
    frames = []
    for seed in args.seeds:
        path = (Path(args.eval_root) / f"{args.run_prefix}_seed{seed}_{args.run_suffix}_eval"
                / "fixed_structures" / f"eval_tv_{structure}.csv")
        df = pd.read_csv(path, usecols=["context_len", "target_index"] + TV_COLS)
        g = df.groupby(["context_len", "target_index"], as_index=False)[TV_COLS].mean()
        g["seed"] = seed
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def mean_std(df: pd.DataFrame, by: list) -> pd.DataFrame:
    out = df.groupby(by)[TV_COLS].agg(["mean", "std"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    return out.reset_index()


def main():
    args = get_args()
    N = args.num_nodes
    out_dir = Path(args.output_dir or args.eval_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    avg_frames, node_frames = [], []
    for structure in get_complementary_pair_names():
        per_seed = load_per_seed(args, structure)
        node_avg_per_seed = per_seed.groupby(["context_len", "seed"], as_index=False)[TV_COLS].mean()
        avg = mean_std(node_avg_per_seed, ["context_len"])
        avg.insert(0, "structure", structure)
        avg_frames.append(avg)
        node = mean_std(per_seed, ["context_len", "target_index"])
        node.insert(0, "structure", structure)
        node_frames.append(node)

    avg_df = pd.concat(avg_frames, ignore_index=True)
    node_df = pd.concat(node_frames, ignore_index=True).merge(
        parent_set_sizes(N), on=["structure", "target_index"], how="left")
    avg_path = out_dir / f"comp_summary_avg_{N}nodes.csv"
    node_path = out_dir / f"comp_summary_per_node_{N}nodes.csv"
    avg_df.to_csv(avg_path, index=False)
    node_df.to_csv(node_path, index=False)

    pd.set_option("display.width", 200)
    print(f"\n=== {N} nodes: node-averaged TV, mean ± std over {len(args.seeds)} seeds ===")
    shown = avg_df[avg_df["context_len"].isin(args.context_lens)].copy()
    for col, label in METHODS:
        shown[label] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(shown[f"{col}_mean"], shown[f"{col}_std"])]
    print(shown[["structure", "context_len"] + [label for _, label in METHODS]].to_string(index=False))

    print(f"\n=== {N} nodes: per-node TV (mean over seeds) ===")
    shown = node_df[node_df["context_len"].isin(args.node_context_lens)].copy()
    for col, label in METHODS:
        shown[label] = shown[f"{col}_mean"].map(lambda v: f"{v:.4f}")
    cols = ["structure", "context_len", "target_index",
            "n_true_parents", "n_naive_parents"] + [label for _, label in METHODS]
    print(shown[cols].to_string(index=False))

    print(f"\nSaved: {avg_path}\nSaved: {node_path}")


if __name__ == "__main__":
    main()
