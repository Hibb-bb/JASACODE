#!/usr/bin/env python3
"""
Per-column view of the mixed tree/chain/general results.

For each selected column (node position), one panel shows the TV distance at a
fixed number of examples for each of the three graphs: Transformer, Naive and
Bayes. Under each graph, the x label lists that graph's parents at the column;
a graph that uses a parent no other graph uses at that column is marked.

Input: union_summary_per_node_{N}nodes.csv from summarize_union_eval.py.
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
    get_structure_names,
)


STRUCTURE_FNS = {
    5: get_mixed_graph_structures_5node,
    7: get_mixed_graph_structures,
    10: get_mixed_graph_structures_10node,
}
METHODS = [
    ("tv_bayes", "Bayes (knows the graph)", "tab:green"),
    ("tv_model", "Transformer", "tab:blue"),
    ("tv_naive", "Naive (no graph)", "tab:orange"),
]


def get_args():
    p = argparse.ArgumentParser(
        description="Per-column TV bars for each training graph",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--per-node-csv", required=True)
    p.add_argument("--num-nodes", type=int, required=True, choices=sorted(STRUCTURE_FNS))
    p.add_argument("--context-len", type=int, default=500)
    p.add_argument("--columns", type=int, nargs="+", default=[4, 5, 6])
    p.add_argument("--output", required=True)
    return p.parse_args()


def main():
    args = get_args()
    names = get_structure_names()
    templates = [compile_template_from_structure(bn)
                 for bn in STRUCTURE_FNS[args.num_nodes](seed=42)]
    parents = {name: [tpl.parent_idx[t].tolist() for t in range(args.num_nodes)]
               for name, tpl in zip(names, templates)}

    df = pd.read_csv(args.per_node_csv)
    df = df[df["context_len"] == args.context_len]

    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(1, len(args.columns), figsize=(5.2 * len(args.columns), 5.4),
                             sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.26
    x = np.arange(len(names))

    for ax, col in zip(axes, args.columns):
        sub = df[df["target_index"] == col].set_index("structure").loc[names]
        for k, (key, label, color) in enumerate(METHODS):
            yerr = sub[f"{key}_std"].fillna(0).values if key == "tv_model" else None
            ax.bar(x + (k - 1) * width, sub[f"{key}_mean"].values, width,
                   yerr=yerr, capsize=3, color=color, label=label)

        tick_labels, unique_flags = [], []
        for name in names:
            own = parents[name][col]
            others = {p for other in names if other != name for p in parents[other][col]}
            only_here = [p for p in own if p not in others]
            own_str = ", ".join(str(p) for p in own) if own else "none"
            line = f"{name.title()}\nparents: {own_str}"
            if only_here:
                line += f"\nonly {name} uses {', '.join(str(p) for p in only_here)}"
            tick_labels.append(line)
            unique_flags.append(bool(only_here))
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, fontsize=11)
        for tick, flagged in zip(ax.get_xticklabels(), unique_flags):
            if flagged:
                tick.set_color("tab:red")
        ax.set_title(f"Predicting node {col}")
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].set_ylabel(f"TV distance at {args.context_len} examples (lower is better)")
    axes[0].legend(fontsize=11, loc="upper left")
    fig.suptitle(f"Mixed training on tree + chain + general ({args.num_nodes} nodes): "
                 f"one rule per node position, not per graph", fontsize=15)
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
