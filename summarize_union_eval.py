#!/usr/bin/env python3
"""
Summarize fixed-structure eval CSVs that include the union-of-parents baseline
(output of eval_fixed_structures.py --union-parents), across seeds.

Writes, under --output-dir:
  union_summary_avg_{N}nodes.csv       node-averaged TV, mean/std across seeds
  union_summary_per_node_{N}nodes.csv  per-node TV, mean/std across seeds, with
                                       true / union / naive parent-set sizes
  union_zoom_{N}nodes.png              node-averaged TV for >= --zoom-min examples
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import (
    compile_template_from_structure,
    get_mixed_graph_structures,
    get_mixed_graph_structures_5node,
    get_mixed_graph_structures_10node,
    GRAPH_FAMILIES,
    get_graph_family,
    structure_title,
)


METHODS = [
    ("tv_model", "Transformer"),
    ("tv_naive", "Naive"),
    ("tv_bayes", "Bayes"),
    ("tv_union_bayes", "Bayes (union parents)"),
]
TV_COLS = [c for c, _ in METHODS]
STRUCTURE_FNS = {
    5: get_mixed_graph_structures_5node,
    7: get_mixed_graph_structures,
    10: get_mixed_graph_structures_10node,
}


def get_args():
    p = argparse.ArgumentParser(
        description="Tables and zoomed plot for evals with the union-of-parents baseline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--eval-root", required=True,
                   help="Directory containing {prefix}_seed{seed}_{suffix}_eval/fixed_structures")
    p.add_argument("--run-prefix", default="mixed")
    p.add_argument("--run-suffix", default="ctx500_train20000")
    p.add_argument("--num-nodes", type=int, required=True, choices=sorted(STRUCTURE_FNS))
    p.add_argument("--graph-family", default="paper", choices=["paper", *GRAPH_FAMILIES])
    p.add_argument("--seeds", type=int, nargs="+", default=[1111, 2222, 3333, 4444, 5555])
    p.add_argument("--context-lens", type=int, nargs="+", default=[10, 20, 50, 100, 200, 500],
                   help="Context lengths printed in the node-averaged table")
    p.add_argument("--node-context-lens", type=int, nargs="+", default=[100, 500],
                   help="Context lengths printed in the per-node table")
    p.add_argument("--zoom-min", type=int, default=50,
                   help="Smallest number of examples shown in the zoomed plot")
    p.add_argument("--output-dir", default=None, help="Defaults to --eval-root")
    return p.parse_args()


def parent_set_sizes(num_nodes: int, family: str) -> pd.DataFrame:
    structures, names = get_graph_family(family, num_nodes, seed=42)
    templates = [compile_template_from_structure(bn) for bn in structures]
    union = [
        np.unique(np.concatenate([tpl.parent_idx[t] for tpl in templates]))
        for t in range(num_nodes)
    ]
    rows = []
    for name, tpl in zip(names, templates):
        for t in range(num_nodes):
            rows.append({
                "structure": name,
                "target_index": t,
                "n_true_parents": int(tpl.parent_idx[t].size),
                "n_union_parents": int(union[t].size),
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

    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    avg_frames, node_frames = [], []
    _, structure_names = get_graph_family(args.graph_family, N, seed=42)
    for ax, structure in zip(axes, structure_names):
        per_seed = load_per_seed(args, structure)

        node_avg_per_seed = per_seed.groupby(["context_len", "seed"], as_index=False)[TV_COLS].mean()
        avg = mean_std(node_avg_per_seed, ["context_len"])
        avg.insert(0, "structure", structure)
        avg_frames.append(avg)

        node = mean_std(per_seed, ["context_len", "target_index"])
        node.insert(0, "structure", structure)
        node_frames.append(node)

        zoom = avg[avg["context_len"] >= args.zoom_min]
        for col, label in METHODS:
            ax.errorbar(zoom["context_len"], zoom[f"{col}_mean"], yerr=zoom[f"{col}_std"],
                        marker="o", capsize=3, label=label)
        ax.set_title(structure_title(structure))
        ax.set_xlabel("Number of Examples")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("TV Distance (avg over nodes)")
    axes[0].legend(fontsize=11)
    fig.suptitle(f"Mixed Graph ({N} Nodes), {args.zoom_min}+ examples")
    fig.tight_layout()
    png_path = out_dir / f"union_zoom_{N}nodes.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    avg_df = pd.concat(avg_frames, ignore_index=True)
    node_df = pd.concat(node_frames, ignore_index=True).merge(
        parent_set_sizes(N, args.graph_family), on=["structure", "target_index"], how="left")
    avg_path = out_dir / f"union_summary_avg_{N}nodes.csv"
    node_path = out_dir / f"union_summary_per_node_{N}nodes.csv"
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
            "n_true_parents", "n_union_parents", "n_naive_parents"] + [label for _, label in METHODS]
    print(shown[cols].to_string(index=False))

    print(f"\nSaved: {png_path}\nSaved: {avg_path}\nSaved: {node_path}")


if __name__ == "__main__":
    main()
