#!/usr/bin/env python3
"""
How much graph structure do trained models recover in context, compared with the ideal
Bayesian learner that only sees the data (evals from eval_fixed_structures.py --union-parents
--family-bayes).

All baselines are posterior means under the training prior (Uniform(0, CPT_UPPER) CPT entries):
  union parents   ignores which graph generated the data (0% structure recovered)
  true parents    knows the graph (100%)
  family average  Bayesian model averaging over the training family: the ideal data-only learner

Gap closed of a method X at a context length = (TV_union - TV_X) / (TV_union - TV_true), using
TV averaged over nodes and seeds. Undefined (not plotted) where union and true parents coincide.

Figure (--output): top row TV vs number of examples (>= --zoom-min); bottom row gap closed (%),
with the family average's mean posterior probability of the true graph at the last node (%).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import GRAPH_FAMILIES, get_graph_family, structure_title

BASE_COLS = ["tv_bayes_post", "tv_union_post", "tv_family", "post_true"]
RUN_COLORS = ["C7", "C0", "C4", "C6"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", nargs=2, action="append", metavar=("LABEL", "DIR"), required=True,
                   help="Eval root holding {prefix}_seed{seed}_{suffix}_eval/fixed_structures.")
    p.add_argument("--graph-family", required=True, choices=["paper", *GRAPH_FAMILIES])
    p.add_argument("--run-prefix", default="mixed")
    p.add_argument("--run-suffix", default="ctx500_train20000")
    p.add_argument("--seeds", type=int, nargs="+", default=[1111, 2222, 3333])
    p.add_argument("--num-nodes", type=int, default=7)
    p.add_argument("--min-context", type=int, default=50,
                   help="Smallest context length in the bottom row (models were trained at 500).")
    p.add_argument("--zoom-min", type=int, default=50, help="Smallest context length in the top row.")
    p.add_argument("--table-context-lens", type=int, nargs="+", default=[20, 100, 500])
    p.add_argument("--title", default=None)
    p.add_argument("--output", required=True)
    return p.parse_args()


def load_avg(run_dir, structure, args):
    """TV averaged over episodes and nodes per (seed, context_len), then over seeds."""
    frames = []
    for seed in args.seeds:
        path = (Path(run_dir) / f"{args.run_prefix}_seed{seed}_{args.run_suffix}_eval"
                / "fixed_structures" / f"eval_tv_{structure}.csv")
        if not path.exists():
            continue
        df = pd.read_csv(path, usecols=["context_len", "target_index", "tv_model"] + BASE_COLS)
        node = df.groupby(["context_len", "target_index"], as_index=False).mean()
        avg = node.groupby("context_len").mean().drop(columns="target_index")
        # Earlier targets see fewer columns (column 0 alone cannot tell the graphs apart), so the
        # graph posterior is reported at the last target, which sees every column.
        last = node[node["target_index"] == args.num_nodes - 1].set_index("context_len")["post_true"]
        frames.append(avg.assign(post_true_last=last, seed=seed))
    if not frames:
        raise SystemExit(f"No --family-bayes eval CSVs for {structure} under {run_dir}")
    per_seed = pd.concat(frames)
    return per_seed.groupby(level=0).mean().drop(columns="seed"), per_seed["seed"].nunique()


def gap_closed(tv, union, true):
    width = union - true
    return np.where(np.abs(width) > 0.01 * union, 100.0 * (union - tv) / width, np.nan)


def main():
    args = parse_args()
    _, structures = get_graph_family(args.graph_family, args.num_nodes, seed=42)
    data = {(label, s): load_avg(d, s, args) for label, d in args.run for s in structures}
    labels = [label for label, _ in args.run]

    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(2, len(structures), figsize=(16, 9), squeeze=False)
    rows = []
    for col, s in enumerate(structures):
        ref, _ = data[(labels[0], s)]
        x = ref.index.to_numpy()

        ax = axes[0, col]
        zoom = x >= args.zoom_min
        for i, label in enumerate(labels):
            avg, _ = data[(label, s)]
            ax.plot(x[zoom], avg["tv_model"].to_numpy()[zoom], "o-", color=RUN_COLORS[i % len(RUN_COLORS)],
                    label=label)
        ax.plot(x[zoom], ref["tv_union_post"].to_numpy()[zoom], "o-", color="C3", label="Bayes, union parents")
        ax.plot(x[zoom], ref["tv_family"].to_numpy()[zoom], "s--", color="k",
                label="Bayes, averaged over the family (ideal)")
        ax.plot(x[zoom], ref["tv_bayes_post"].to_numpy()[zoom], "o-", color="C2", label="Bayes, true graph")
        ax.set_title(structure_title(s))
        ax.set_xlabel("Number of Examples")
        ax.grid(True, alpha=0.3)

        ax = axes[1, col]
        keep = x >= args.min_context
        union, true = ref["tv_union_post"].to_numpy(), ref["tv_bayes_post"].to_numpy()
        fam_gap = gap_closed(ref["tv_family"].to_numpy(), union, true)
        if np.all(np.isnan(fam_gap[keep])):
            ax.text(0.5, 0.5, "union parents = true parents\n(gap undefined)", ha="center", va="center",
                    transform=ax.transAxes)
        else:
            for i, label in enumerate(labels):
                avg, _ = data[(label, s)]
                ax.plot(x[keep], gap_closed(avg["tv_model"].to_numpy(), union, true)[keep], "o-",
                        color=RUN_COLORS[i % len(RUN_COLORS)], label=label)
            ax.plot(x[keep], fam_gap[keep], "s--", color="k", label="Bayes, averaged over the family (ideal)")
        ax.plot(x[keep], 100.0 * ref["post_true_last"].to_numpy()[keep], ":", color="k", linewidth=2,
                label=f"Ideal learner's P(true graph | data), node n{args.num_nodes - 1}")
        ax.axhline(0, color="C3", linewidth=1)
        ax.axhline(100, color="C2", linewidth=1)
        ax.set_xscale("log")
        ax.set_ylim(-50, 110)
        ax.set_xlabel("Number of Examples")
        ax.grid(True, alpha=0.3)

        for m in args.table_context_lens:
            if m not in ref.index:
                continue
            j = int(np.flatnonzero(x == m)[0])
            row = {"graph": s, "context_len": m, "union": union[j], "true": true[j],
                   "family": ref["tv_family"].iloc[j], "family_gap_%": fam_gap[j],
                   f"P(true graph | n{args.num_nodes - 1})_%": 100.0 * ref["post_true_last"].iloc[j]}
            for label in labels:
                tv = data[(label, s)][0]["tv_model"].iloc[j]
                row[label] = tv
                row[f"{label} gap_%"] = float(gap_closed(np.array([tv]), union[j:j + 1], true[j:j + 1])[0])
            rows.append(row)

    axes[0, 0].set_ylabel("TV Distance (avg over nodes)")
    axes[1, 0].set_ylabel("Gap closed (%)\n0 = union parents, 100 = true graph")
    axes[0, 0].legend(fontsize=10)
    axes[1, 0].legend(fontsize=10, loc="lower right")
    fig.suptitle(args.title or f"Structure recovery in context: {args.graph_family} family")
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)

    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
