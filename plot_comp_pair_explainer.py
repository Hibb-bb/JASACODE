#!/usr/bin/env python3
"""
Explainer figures for the two-graph (complementary pair) experiment.

Writes, under --output-dir:
  comp_pair_graphs_{N}nodes.png    the two graphs as arc diagrams + parent matrix
  comp_pair_per_node_{N}nodes.png  per-node TV at --context-len and the TV curve
                                   of the last node
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Rectangle
import pandas as pd

from data import get_complementary_pair_names, get_complementary_pair_templates


COLOR_A = "#1f77b4"
COLOR_B = "#ff7f0e"
METHOD_STYLE = [
    ("tv_model", "Transformer", "#1f77b4"),
    ("tv_naive", "Naive", "#ff7f0e"),
    ("tv_bayes", "Bayes", "#2ca02c"),
]


def get_args():
    p = argparse.ArgumentParser(
        description="Explainer figures for the two-graph experiment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--summary-csv", required=True,
                   help="comp_summary_per_node_{N}nodes.csv from summarize_comp_pair_eval.py")
    p.add_argument("--num-nodes", type=int, default=10)
    p.add_argument("--context-len", type=int, default=500)
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


def draw_arcs(ax, parent_idx, n, color, title, highlight):
    for i in range(n):
        for j in parent_idx[i]:
            d = i - j
            hi = i == highlight
            ax.add_patch(Arc(((i + j) / 2, 0), d, d * 0.7, theta1=0, theta2=180,
                             color=color if hi else "0.75", lw=2.2 if hi else 1.0,
                             zorder=3 if hi else 1))
    for i in range(n):
        hi_parent = i in parent_idx[highlight]
        ax.scatter(i, 0, s=420, zorder=4,
                   color=color if (i == highlight or hi_parent) else "white",
                   edgecolors="black")
        ax.text(i, 0, str(i), ha="center", va="center", zorder=5, fontsize=11,
                color="white" if (i == highlight or hi_parent) else "black")
    ax.set_xlim(-0.7, n - 0.3)
    ax.set_ylim(-0.8, (n - 1) * 0.37)
    ax.set_aspect("equal")
    ax.axis("off")
    parents = ", ".join(str(j) for j in sorted(parent_idx[highlight]))
    ax.set_title(f"{title}\nnode {highlight} uses nodes {parents}", fontsize=13)


def graphs_figure(n, out_path):
    names = get_complementary_pair_names()
    templates = get_complementary_pair_templates(n)
    fig = plt.figure(figsize=(16, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 1])
    ax_a, ax_b, ax_m = (fig.add_subplot(gs[0, k]) for k in range(3))

    draw_arcs(ax_a, templates[0].parent_idx, n, COLOR_A,
              "(a) Graph A: parent if distance is odd", highlight=n - 1)
    draw_arcs(ax_b, templates[1].parent_idx, n, COLOR_B,
              "(b) Graph B: parent if distance is even", highlight=n - 1)
    for ax in (ax_a, ax_b):
        ax.text((n - 1) / 2, -0.7, "arrows go left to right (earlier node -> later node)",
                ha="center", fontsize=10, color="0.35")

    parents_a = [set(map(int, templates[0].parent_idx[i])) for i in range(n)]
    for i in range(n):
        for j in range(n):
            if j < i:
                in_a = j in parents_a[i]
                color, label = (COLOR_A, "A") if in_a else (COLOR_B, "B")
                ax_m.add_patch(Rectangle((j, i), 1, 1, color=color, alpha=0.85))
                ax_m.text(j + 0.5, i + 0.5, label, ha="center", va="center",
                          color="white", fontsize=9, fontweight="bold")
            else:
                ax_m.add_patch(Rectangle((j, i), 1, 1, facecolor="white", edgecolor="0.9"))
    ax_m.set_xlim(0, n)
    ax_m.set_ylim(n, 0)
    ax_m.set_aspect("equal")
    ax_m.set_xticks([k + 0.5 for k in range(n)], [str(k) for k in range(n)])
    ax_m.set_yticks([k + 0.5 for k in range(n)], [str(k) for k in range(n)])
    ax_m.set_xlabel("earlier node")
    ax_m.set_ylabel("node being predicted")
    ax_m.set_title("(c) Each earlier node is a parent\nin exactly one graph", fontsize=13)

    fig.suptitle(f"The two training graphs ({n} nodes). Training mixes them 50/50; "
                 f"the model is never told which one it sees.", fontsize=14, y=1.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def per_node_figure(df, n, ctx, out_path):
    names = get_complementary_pair_names()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    nodes = list(range(n))
    ticks = [f"{i}\n({ctx / 2 ** i:.0f})" if ctx / 2 ** i >= 1 else f"{i}\n(<1)" for i in nodes]

    for ax, name, title in zip(axes[:2], names, ["(a) Graph A", "(b) Graph B"]):
        sub = df[(df["structure"] == name) & (df["context_len"] == ctx)].sort_values("target_index")
        ax.axvspan(6.5, n - 0.5, color="0.92", zorder=0)
        ax.text(n - 1.0, 0.005, "naive has\nfew examples\nper cell", ha="center", va="bottom",
                fontsize=10, color="0.3")
        for col, label, color in METHOD_STYLE:
            ax.plot(sub["target_index"], sub[f"{col}_mean"], marker="o", color=color, label=label)
        ax.set_xticks(nodes, ticks)
        ax.set_xlabel(f"node  (examples per naive cell at {ctx} examples)")
        ax.set_title(f"{title}: error per node, {ctx} examples", fontsize=13)
        ax.set_ylim(0, 0.26)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("TV distance (lower is better)")
    axes[0].legend(loc="upper left")

    ax = axes[2]
    last = n - 1
    for name, ls, gname in zip(names, ["-", "--"], ["A", "B"]):
        sub = df[(df["structure"] == name) & (df["target_index"] == last)
                 & (df["context_len"] >= 50)].sort_values("context_len")
        for col, label, color in METHOD_STYLE:
            ax.plot(sub["context_len"], sub[f"{col}_mean"], ls=ls, marker="o", ms=4,
                    color=color, label=f"{label}, graph {gname}")
    ax.set_xlabel("number of examples")
    ax.set_title(f"(c) Node {last}: transformer stops improving", fontsize=13)
    ax.set_ylim(0, None)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    args = get_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.summary_csv)
    g_path = out_dir / f"comp_pair_graphs_{args.num_nodes}nodes.png"
    p_path = out_dir / f"comp_pair_per_node_{args.num_nodes}nodes.png"
    graphs_figure(args.num_nodes, g_path)
    per_node_figure(df, args.num_nodes, args.context_len, p_path)
    print(f"Saved: {g_path}\nSaved: {p_path}")


if __name__ == "__main__":
    main()
