#!/usr/bin/env python3
"""
Figures for the random-DAG HPO (train_random_dag_7node_hpo_job.sh).

1. hpo_best_vs_paper.png: test TV at --context-len on random DAGs and tree/chain/general for
   the paper run (--reference-dir) and the selected config of each arch x loss
   (lowest minimum val/tv_true for --select-seed), mean +- std over --seeds, with the naive
   and Bayes baselines.
2. hpo_grid_val.png: minimum val/tv_true of the --select-seed run for every stage-1 config.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize_random_dag_hpo import config_dirs, seed_record, val_summary

TEST_SETS = [("random", "Random DAGs"), ("tree", "Tree"), ("chain", "Chain"), ("general", "General")]
ARCH_LABEL = {"gpt2": "GPT-2 12L", "theory": "Theory 2L/1H"}
LOSS_LABEL = {"tv": "TV loss", "ce": "cross-entropy"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hpo-root", type=str, required=True)
    p.add_argument("--reference-dir", type=str, required=True)
    p.add_argument("--reference-label", type=str, default="Paper run (GPT-2 12L, bs16, lr 3e-4)")
    p.add_argument("--run-suffix", type=str, default="7nodes_p=0.7to1.0_ctx500")
    p.add_argument("--seeds", type=int, nargs="+", default=[1111, 2222, 3333])
    p.add_argument("--select-seed", type=int, default=1111)
    p.add_argument("--context-len", type=int, default=500)
    p.add_argument("--num-nodes", type=int, default=7)
    return p.parse_args()


def seed_stats(cfg_dir, args):
    recs = [seed_record(cfg_dir, f"rdag_seed{s}_{args.run_suffix}", args.context_len)
            for s in args.seeds if (cfg_dir / f"rdag_seed{s}_{args.run_suffix}_eval").exists()]
    out = {}
    for key, _ in TEST_SETS:
        for prefix in ("tv", "naive", "bayes"):
            vals = [r[f"{prefix}_{key}"] for r in recs if f"{prefix}_{key}" in r]
            out[f"{prefix}_{key}"] = (np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
    out["n"] = len(recs)
    return out


def main():
    args = parse_args()
    root = Path(args.hpo_root)

    grid = {}
    for cfg_dir, cfg in config_dirs(root):
        v = val_summary(cfg_dir / f"rdag_seed{args.select_seed}_{args.run_suffix}" / "logs" / "version_0" / "metrics.csv")
        if v is not None:
            grid[(cfg["arch"], cfg["loss"], cfg["batch"], cfg["lr_str"])] = (v["val_min"], cfg_dir)

    entries = [(args.reference_label, seed_stats(Path(args.reference_dir), args))]
    for arch in ("gpt2", "theory"):
        for loss in ("tv", "ce"):
            cands = [(val, key, d) for key, (val, d) in grid.items() if key[:2] == (arch, loss)]
            if not cands:
                continue
            _, key, cfg_dir = min(cands)
            label = f"{ARCH_LABEL[arch]}, {LOSS_LABEL[loss]} (bs{key[2]}, lr {key[3]})"
            entries.append((label, seed_stats(cfg_dir, args)))

    # Figure 1: best configs vs paper run
    fig, ax = plt.subplots(figsize=(12, 5.2))
    n = len(entries)
    width = 0.8 / n
    colors = ["#999999", "#1f77b4", "#aec7e8", "#d62728", "#ff9896"]
    base = entries[0][1]
    for g, (key, _) in enumerate(TEST_SETS):
        for name, style in (("naive", ":"), ("bayes", "--")):
            y = base[f"{name}_{key}"][0]
            ax.hlines(y, g - 0.42, g + 0.42, colors="k", linestyles=style, linewidth=1.5,
                      label=("Naive" if name == "naive" else "Bayes") if g == 0 else None)
    for i, (label, st) in enumerate(entries):
        xs = np.arange(len(TEST_SETS)) - 0.4 + width * (i + 0.5)
        means = [st[f"tv_{k}"][0] for k, _ in TEST_SETS]
        stds = [st[f"tv_{k}"][1] for k, _ in TEST_SETS]
        ax.bar(xs, means, width, yerr=stds, capsize=3, color=colors[i % len(colors)],
               label=f"{label}, {st['n']} seeds")
        for x, m in zip(xs, means):
            ax.text(x, m + 0.002, f"{m:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(np.arange(len(TEST_SETS)))
    ax.set_xticklabels([t for _, t in TEST_SETS], fontsize=12)
    ax.set_ylabel(f"TV distance at {args.context_len} examples", fontsize=12)
    ax.set_title(f"Random-DAG training ({args.num_nodes} nodes, dense, 50k steps): best config per model and loss", fontsize=13)
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out1 = root / "hpo_best_vs_paper.png"
    fig.savefig(out1, dpi=150)
    plt.close(fig)
    print(f"Saved: {out1}")

    # Figure 2: stage-1 validation grid
    batches = sorted({k[2] for k in grid})
    lrs = sorted({k[3] for k in grid}, key=float)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    vmax = max(v for v, _ in grid.values())
    for ax, (arch, loss) in zip(axes, [(a, l) for a in ("gpt2", "theory") for l in ("tv", "ce")]):
        mat = np.full((len(batches), len(lrs)), np.nan)
        for i, b in enumerate(batches):
            for j, lr in enumerate(lrs):
                if (arch, loss, b, lr) in grid:
                    mat[i, j] = grid[(arch, loss, b, lr)][0]
        im = ax.imshow(mat, cmap="viridis_r", vmin=0.03, vmax=vmax, aspect="auto")
        best = np.nanmin(mat)
        for i in range(len(batches)):
            for j in range(len(lrs)):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=11,
                            color="w" if mat[i, j] > 0.08 else "k",
                            fontweight="bold" if mat[i, j] == best else "normal")
        ax.set_xticks(range(len(lrs)))
        ax.set_xticklabels([f"lr {lr}" for lr in lrs])
        ax.set_yticks(range(len(batches)))
        ax.set_yticklabels([f"bs {b}" for b in batches])
        ax.set_title(f"{ARCH_LABEL[arch]}, {LOSS_LABEL[loss]}", fontsize=12)
    fig.colorbar(im, ax=axes, shrink=0.85, label="min val TV vs true CPT")
    fig.suptitle(f"Stage 1 (seed {args.select_seed}): validation TV on held-out random DAGs", fontsize=13)
    out2 = root / "hpo_grid_val.png"
    fig.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out2}")


if __name__ == "__main__":
    main()
