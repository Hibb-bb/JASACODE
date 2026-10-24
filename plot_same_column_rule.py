#!/usr/bin/env python3
"""
Per-column view of the mixed tree/chain/general results.

Each panel is one node position. Bars compare:
  Bayes          — MLE on that graph's true parents
  Shared-parent  — MLE on parents used by at least two of the three graphs
  Union-parent   — MLE on the union of parents across the three graphs
  Transformer
  Naive          — MLE on all preceding nodes

The shared-parent set is the hypothesized fixed rule: one parent set per
column, built from the training mix, not from the test graph.
"""
import argparse
from collections import Counter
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
    init_graph_params_uniform,
)
from data.multigraph_sampler import sample_many_graphs
from utils.evaluate import (
    _compute_parent_cfg,
    _mle_given_parent_set,
    _tv_abs_binary_safe,
)


STRUCTURE_FNS = {
    5: get_mixed_graph_structures_5node,
    7: get_mixed_graph_structures,
    10: get_mixed_graph_structures_10node,
}
METHODS = [
    ("tv_bayes", "Bayes (true parents)", "tab:green"),
    ("tv_shared", "Shared-parent MLE", "tab:purple"),
    ("tv_union_bayes", "Union-parent MLE", "tab:red"),
    ("tv_model", "Transformer", "tab:blue"),
    ("tv_naive", "Naive (all earlier)", "tab:orange"),
]
SIMPLE_METHODS = ["tv_bayes", "tv_model", "tv_naive"]


def get_args():
    p = argparse.ArgumentParser(
        description="Per-column TV bars including shared-parent and union-parent MLE",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--per-node-csv", required=True)
    p.add_argument("--num-nodes", type=int, required=True, choices=sorted(STRUCTURE_FNS))
    p.add_argument("--context-len", type=int, default=500)
    p.add_argument("--columns", type=int, nargs="+", default=[4, 5, 6])
    p.add_argument("--num-episodes", type=int, default=5000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--simple", action="store_true",
                   help="Only Bayes, Transformer and Naive bars; skips the shared-parent simulation")
    p.add_argument("--output", required=True)
    return p.parse_args()


def ordinal(k):
    suffix = "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{k}{suffix}"


def majority_parents(parents_by_graph, col):
    """Parents that appear in at least two graphs at this column."""
    counts = Counter()
    for own in parents_by_graph.values():
        counts.update(own[col])
    return sorted(p for p, n in counts.items() if n >= 2)


def shared_parent_tv(template, shared_idx, col, context_len, num_episodes, seed):
    """Mean TV of MLE that conditions on shared_idx, against the true CPT."""
    rng = np.random.default_rng(seed)
    p1_list = init_graph_params_uniform(template, num_graphs=num_episodes, seed=seed)
    L = context_len + 1
    graph_ids = np.arange(num_episodes, dtype=np.int64)
    X_full = sample_many_graphs(
        template=template,
        p1_list=p1_list,
        graph_ids=graph_ids,
        num_examples=L,
        rng=rng,
    )
    cfg = _compute_parent_cfg(X_full[:, L - 1, :], template.parent_idx[col])
    p_true = p1_list[col][graph_ids, cfg].astype(np.float64)
    p_hat, tot = _mle_given_parent_set(X_full, np.asarray(shared_idx, dtype=np.int64), col)
    tv = _tv_abs_binary_safe(p_hat, p_true)
    tv = np.where(tot == 0, 1.0, tv)
    return float(tv.mean())


def main():
    args = get_args()
    names = get_structure_names()
    templates = [compile_template_from_structure(bn)
                 for bn in STRUCTURE_FNS[args.num_nodes](seed=42)]
    parents = {name: [tpl.parent_idx[t].tolist() for t in range(args.num_nodes)]
               for name, tpl in zip(names, templates)}
    tpl_by_name = dict(zip(names, templates))
    paper_labels = {name: [ord(node) - ord("A") for node in tpl.topo_nodes]
                    for name, tpl in zip(names, templates)}

    df = pd.read_csv(args.per_node_csv)
    df = df[df["context_len"] == args.context_len].copy()

    methods = [m for m in METHODS if m[0] in SIMPLE_METHODS] if args.simple else METHODS
    shared_by_col = {col: majority_parents(parents, col) for col in args.columns}
    print("Shared-parent rule (parents in at least 2 graphs):")
    for col, shared in shared_by_col.items():
        print(f"  node {col}: {shared}")

    df["tv_shared_mean"] = np.nan
    df["tv_shared_std"] = 0.0
    for col in [] if args.simple else args.columns:
        shared = shared_by_col[col]
        for name in names:
            tv = shared_parent_tv(
                tpl_by_name[name], shared, col,
                args.context_len, args.num_episodes, args.seed,
            )
            mask = (df["structure"] == name) & (df["target_index"] == col)
            df.loc[mask, "tv_shared_mean"] = tv
            print(f"  {name} node {col}: shared-parent TV = {tv:.4f}")

    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(
        1, len(args.columns),
        figsize=(6.0 * len(args.columns), 5.8),
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    n_methods = len(methods)
    width = 0.7 / n_methods
    x = np.arange(len(names))
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * width

    for ax, col in zip(axes, args.columns):
        sub = df[df["target_index"] == col].set_index("structure").loc[names]
        for k, (key, label, color) in enumerate(methods):
            yerr = sub[f"{key}_std"].fillna(0).values if key == "tv_model" else None
            ax.bar(x + offsets[k], sub[f"{key}_mean"].values, width,
                   yerr=yerr, capsize=3, color=color, label=label)

        tick_labels, unique_flags = [], []
        for name in names:
            own = parents[name][col]
            others = {p for other in names if other != name for p in parents[other][col]}
            only_here = [p for p in own if p not in others]
            if args.simple:
                label = paper_labels[name]
                own_str = ", ".join(str(label[p]) for p in sorted(own, key=label.__getitem__))
                line = (f"{name.title()}: node {label[col]}\n"
                        f"parent{'s' if len(own) > 1 else ''}: {own_str or 'none'}")
            else:
                own_str = ", ".join(str(p) for p in own) if own else "none"
                line = f"{name.title()}\ntrue: {own_str}"
                if only_here:
                    line += f"\nonly {name} uses {', '.join(str(p) for p in only_here)}"
            tick_labels.append(line)
            unique_flags.append(bool(only_here))
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, fontsize=11)
        for tick, flagged in zip(ax.get_xticklabels(), unique_flags):
            if flagged:
                tick.set_color("tab:red")
        shared_str = ", ".join(str(p) for p in shared_by_col[col]) or "none"
        if args.simple:
            ax.set_title(f"Predicting the {ordinal(col + 1)} variable in the sequence")
        else:
            ax.set_title(f"Predicting node {col}\nshared-parent rule: {{{shared_str}}}")
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].set_ylabel(f"TV distance at {args.context_len} examples (lower is better)")
    axes[0].legend(fontsize=10, loc="upper left")
    if args.simple:
        fig.suptitle(
            f"One transformer trained on a mix of tree, chain and general graphs "
            f"({args.num_nodes} nodes), tested on each graph",
            fontsize=15,
        )
        fig.text(0.5, -0.04,
                 "Node numbers follow the paper's graph figure. Red label: this graph's parent "
                 "sits at a sequence position that the other two graphs do not use as a parent here.",
                 ha="center", fontsize=12, color="tab:red")
    else:
        fig.suptitle(
            f"Mixed training on tree + chain + general ({args.num_nodes} nodes): "
            f"one parent set per position",
            fontsize=15,
        )
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
