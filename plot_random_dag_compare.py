#!/usr/bin/env python3
"""
Compare trained runs on the fixed tree/chain/general evaluation (or a lag-chain family, see
--graph-family).

Each --run LABEL DIR points to a directory with
{run_prefix}_seed{seed}_{run_suffix}_eval/fixed_structures (e.g. the paper random-DAG run and
selected HPO configs, or a mixed-graph config's fixed_naive_eval directory). Per structure, TV is averaged over episodes per
(seed, context_len, node), then mean +- std over seeds. Naive and Bayes come from the first run.

Outputs in --output-dir (with optional --tag suffix):
  compare_zoom_7nodes{tag}.png      node-averaged TV vs number of examples (>= --zoom-min)
  compare_per_node_7nodes{tag}.png  per-node TV at --context-len
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import GRAPH_FAMILIES, get_graph_family, structure_title
from utils.kl_metrics import plotting_metric

TV_COLS = ["tv_model", "tv_naive", "tv_bayes"]
COLORS = ["#7f7f7f", "#1f77b4", "#d62728", "#ff9896", "#aec7e8", "#9467bd"]
# Naive, Bayes and union Bayes keep C1/C2/C3 as in the union_zoom plot; runs avoid those colors.
ZOOM_RUN_COLORS = ["C7", "C0", "C4", "C6", "C5", "C8"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", nargs=2, action="append", metavar=("LABEL", "DIR"), required=True)
    p.add_argument("--run-prefix", type=str, default="rdag",
                   help="Run name prefix: rdag (random-DAG runs) or mixed (mixed-graph runs).")
    p.add_argument("--run-suffix", type=str, default="7nodes_p=0.7to1.0_ctx500")
    p.add_argument("--show-union", action="store_true",
                   help="Also plot the union-of-parents Bayes baseline (evals with --union-parents).")
    p.add_argument("--union-fully-connected", action="store_true",
                   help="With --show-union, use the saved Naive baseline as union Bayes. "
                        "Only use when the training-family union contains every preceding node, "
                        "as for random-DAG training; these are then identical MLE estimators.")
    p.add_argument("--title", type=str, default=None, help="Zoom figure title.")
    p.add_argument("--seeds", type=int, nargs="+", default=[1111, 2222, 3333])
    p.add_argument("--num-nodes", type=int, default=7)
    p.add_argument("--graph-family", type=str, default="paper", choices=["paper", *GRAPH_FAMILIES],
                   help="Evaluated family: paper = tree/chain/general.")
    p.add_argument("--context-len", type=int, default=500)
    p.add_argument("--zoom-min", type=int, default=50)
    p.add_argument("--zoom-max", type=int, default=None)
    p.add_argument("--model-marker", choices=["o", "D", "*"], default=None)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--tag", type=str, default="", help="Suffix for the output file names.")
    p.add_argument("--metric", choices=["tv", "kl"], default="tv")
    args = p.parse_args()
    if args.union_fully_connected and not args.show_union:
        p.error("--union-fully-connected requires --show-union")
    if args.run_prefix == "rdag":
        args.show_union = False
        args.union_fully_connected = False
    return args


def load(run_dir, structure, args):
    frames = []
    for seed in args.seeds:
        path = (Path(run_dir) / f"{args.run_prefix}_seed{seed}_{args.run_suffix}_eval"
                / "fixed_structures" / f"eval_tv_{structure}.csv")
        if not path.exists():
            continue
        csv_cols = [c for c in TV_COLS
                    if not (args.union_fully_connected and c == "tv_union_bayes")]
        df = pd.read_csv(path) if args.metric == "kl" else pd.read_csv(path, usecols=["context_len", "target_index"] + csv_cols)
        df = plotting_metric(df, args.metric)
        if args.union_fully_connected:
            # Full-parent union and Naive use the same context counts and empty-cell rule.
            df["tv_union_bayes"] = df["tv_naive"]
        g = df.groupby(["context_len", "target_index"], as_index=False)[TV_COLS].mean()
        g["seed"] = seed
        frames.append(g)
    if not frames:
        raise SystemExit(f"No eval CSVs for {structure} under {run_dir}")
    return pd.concat(frames, ignore_index=True)


def summarize(per_seed, by):
    out = per_seed.groupby(by)[TV_COLS].agg(["mean", "std"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    return out.reset_index().fillna(0.0)


def main():
    args = parse_args()
    metric_label = "KL Divergence (nats)" if args.metric == "kl" else "TV Distance"
    if args.metric == "kl":
        args.tag += "_kl"
    if args.show_union:
        TV_COLS.append("tv_union_bayes")
    union_label = "Bayes (union parents)"
    if args.union_fully_connected:
        union_label = "Bayes (union parents = Naive)"
        print("Training-family union is fully connected: union Bayes equals Naive. "
              "Using saved tv_naive values for both curves.")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, structures = get_graph_family(args.graph_family, args.num_nodes, seed=42)

    data = {}
    for label, run_dir in args.run:
        for s in structures:
            per_seed = load(run_dir, s, args)
            node_avg = per_seed.groupby(["context_len", "seed"], as_index=False)[TV_COLS].mean()
            data[(label, s)] = {
                "avg": summarize(node_avg, ["context_len"]),
                "node": summarize(per_seed, ["context_len", "target_index"]),
                "n_seeds": per_seed["seed"].nunique(),
            }
    labels = [label for label, _ in args.run]
    ref = labels[0]

    # Zoomed node-averaged curves, same style as summarize_union_eval.py's union_zoom plot
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, s in zip(axes, structures):
        for i, label in enumerate(labels):
            d = data[(label, s)]["avg"]
            d = d[d["context_len"] >= args.zoom_min]
            if args.zoom_max is not None:
                d = d[d["context_len"] <= args.zoom_max]
            marker = args.model_marker or ("D" if "CE" in label.replace(",", " ").upper().split() else "o")
            ax.errorbar(d["context_len"], d["tv_model_mean"], yerr=d["tv_model_std"], marker=marker,
                        capsize=3, color=ZOOM_RUN_COLORS[i % len(ZOOM_RUN_COLORS)], label=label)
        d = data[(ref, s)]["avg"]
        d = d[d["context_len"] >= args.zoom_min]
        if args.zoom_max is not None:
            d = d[d["context_len"] <= args.zoom_max]
        ax.errorbar(d["context_len"], d["tv_naive_mean"], yerr=d["tv_naive_std"], marker="o",
                    capsize=3, color="C1", label="Naive")
        ax.errorbar(d["context_len"], d["tv_bayes_mean"], yerr=d["tv_bayes_std"], marker="o",
                    capsize=3, color="C2", label="Bayes")
        if args.show_union:
            union_style = ({"linestyle": "--", "marker": "s", "markerfacecolor": "none",
                            "markersize": 7} if args.union_fully_connected else {"marker": "o"})
            ax.errorbar(d["context_len"], d["tv_union_bayes_mean"], yerr=d["tv_union_bayes_std"],
                        capsize=3, color="C3", label=union_label, **union_style)
        ax.set_title(structure_title(s))
        ax.set_xlabel("Number of Examples")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(f"{metric_label} (avg over nodes)")
    axes[0].legend(fontsize=11)
    fig.suptitle(args.title or f"Random DAG ({args.num_nodes} Nodes), {args.zoom_min}+ examples")
    fig.tight_layout()
    if args.metric == "kl":
        fig.text(.5, .002, "KL(reference || prediction); clip 1e-6; undefined predictions: uniform", ha="center", fontsize=8)
    zoom_path = out_dir / f"compare_zoom_{args.num_nodes}nodes{args.tag}.png"
    fig.savefig(zoom_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Per-node bars at context_len
    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.2), sharey=True)
    nodes = np.arange(args.num_nodes)
    width = 0.8 / len(labels)
    for ax, s in zip(axes, structures):
        for i, label in enumerate(labels):
            d = data[(label, s)]["node"]
            d = d[d["context_len"] == args.context_len].sort_values("target_index")
            ax.bar(nodes - 0.4 + width * (i + 0.5), d["tv_model_mean"], width, yerr=d["tv_model_std"],
                   capsize=2, color=COLORS[i % len(COLORS)], label=label)
        d = data[(ref, s)]["node"]
        d = d[d["context_len"] == args.context_len].sort_values("target_index")
        for j, (nv, bv) in enumerate(zip(d["tv_naive_mean"], d["tv_bayes_mean"])):
            ax.hlines(nv, j - 0.45, j + 0.45, colors="k", linestyles=":", linewidth=1.8,
                      label="Naive" if j == 0 else None)
            ax.hlines(bv, j - 0.45, j + 0.45, colors="k", linestyles="--", linewidth=1.8,
                      label="Bayes (true graph)" if j == 0 else None)
        if args.show_union:
            for j, uv in enumerate(d["tv_union_bayes_mean"]):
                ax.hlines(uv, j - 0.45, j + 0.45, colors="C3", linestyles="-.", linewidth=1.8,
                          label=union_label if j == 0 else None)
        ax.set_xticks(nodes)
        ax.set_xticklabels([f"n{t}" for t in nodes])
        ax.set_title(structure_title(s))
        ax.set_xlabel("Node (code column index)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(f"{metric_label} at {args.context_len} examples")
    axes[-1].legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle(f"Per-node {metric_label} at {args.context_len} examples (mean ± std over seeds)")
    fig.tight_layout()
    node_path = out_dir / f"compare_per_node_{args.num_nodes}nodes{args.tag}.png"
    fig.savefig(node_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {zoom_path}\nSaved: {node_path}")


if __name__ == "__main__":
    main()
