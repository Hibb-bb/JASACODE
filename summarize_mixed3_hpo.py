#!/usr/bin/env python3
"""
Summary table for the mixed tree/chain/general HPO (train_mixed3_7node_hpo_job.sh).

For each config directory {hpo_root}/L{layers}_bs{batch}_lr{lr}:
  - test TV at --context-len, averaged over nodes, per structure (mean/std over seeds)
  - test TV on the nodes whose parent set is not shared with the other two graphs
  - held-out validation TV (val/tv_true) at 80% and 100% of training, and its minimum
Missing or failed seeds are skipped and counted.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

STRUCTURES = ["tree", "chain", "general"]
# (structure, code column) pairs whose parent set appears in only one of the three graphs.
UNSHARED_NODES = [("tree", 4), ("chain", 6), ("general", 5), ("general", 6)]
CONFIG_RE = re.compile(r"^L(\d+)_bs(\d+)_lr([0-9.e-]+)$")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hpo-root", type=str, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1111, 2222, 3333])
    p.add_argument("--context-len", type=int, default=500)
    p.add_argument("--train-steps", type=int, default=50000)
    p.add_argument("--output-csv", type=str, default=None)
    return p.parse_args()


def node_means(csv_path, context_len):
    df = pd.read_csv(csv_path, usecols=["context_len", "target_index", "tv_model", "tv_naive", "tv_bayes"])
    df = df[df["context_len"] == context_len]
    return df.groupby("target_index")[["tv_model", "tv_naive", "tv_bayes"]].mean()


def val_summary(metrics_csv, train_steps):
    df = pd.read_csv(metrics_csv)
    if "val/tv_true" not in df.columns:
        return None
    val = df.loc[df["val/tv_true"].notna(), ["step", "val/tv_true"]].copy()
    if val.empty:
        return None
    val["step"] = val["step"] + 1

    def at(frac):
        target = frac * train_steps
        row = val.iloc[(val["step"] - target).abs().argmin()]
        return float(row["val/tv_true"])

    best = val.loc[val["val/tv_true"].idxmin()]
    return {"val_80": at(0.8), "val_100": at(1.0),
            "val_min": float(best["val/tv_true"]), "val_min_step": int(best["step"])}


def mean_std(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return np.nan, np.nan
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


def main():
    args = parse_args()
    root = Path(args.hpo_root)
    rows = []
    baselines = None

    for cfg_dir in sorted(p for p in root.iterdir() if p.is_dir() and CONFIG_RE.match(p.name)):
        layers, batch, lr = CONFIG_RE.match(cfg_dir.name).groups()
        per_seed = []
        for seed in args.seeds:
            run_name = f"mixed_seed{seed}_ctx{args.context_len}_train20000"
            eval_dir = cfg_dir / "fixed_naive_eval" / f"{run_name}_eval" / "fixed_structures"
            csvs = {s: eval_dir / f"eval_tv_{s}.csv" for s in STRUCTURES}
            if not all(c.exists() for c in csvs.values()):
                continue
            means = {s: node_means(c, args.context_len) for s, c in csvs.items()}
            if baselines is None:
                baselines = means
            record = {f"tv_{s}": float(means[s]["tv_model"].mean()) for s in STRUCTURES}
            for s, t in UNSHARED_NODES:
                record[f"{s}_n{t}"] = float(means[s].loc[t, "tv_model"])
            metrics = cfg_dir / run_name / "logs" / "version_0" / "metrics.csv"
            record.update(val_summary(metrics, args.train_steps) or {})
            per_seed.append(record)

        row = {"layers": int(layers), "batch": int(batch), "lr": float(lr), "n_seeds": len(per_seed)}
        keys = sorted({k for r in per_seed for k in r})
        for k in keys:
            m, sd = mean_std([r[k] for r in per_seed if k in r and np.isfinite(r[k])])
            row[k] = m
            if not k.startswith("val_min_step"):
                row[f"{k}_std"] = sd
        rows.append(row)

    if not rows:
        raise SystemExit(f"No config directories found under {root}")

    table = pd.DataFrame(rows).sort_values(["layers", "batch", "lr"])
    out = Path(args.output_csv) if args.output_csv else root / "hpo_summary.csv"
    table.to_csv(out, index=False)
    print(f"Saved: {out}")

    if baselines is not None:
        print(f"\nBaselines at {args.context_len} examples (node average):")
        for s in STRUCTURES:
            print(f"  {s:8s} naive={baselines[s]['tv_naive'].mean():.4f}  bayes={baselines[s]['tv_bayes'].mean():.4f}")
        print("  unshared nodes bayes: " + "  ".join(
            f"{s}_n{t}={baselines[s].loc[t, 'tv_bayes']:.4f}" for s, t in UNSHARED_NODES))

    cols = ["layers", "batch", "lr", "n_seeds", "tv_tree", "tv_chain", "tv_general",
            "tree_n4", "chain_n6", "general_n5", "general_n6", "val_80", "val_100", "val_min"]
    cols = [c for c in cols if c in table.columns]
    print("\n" + table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
