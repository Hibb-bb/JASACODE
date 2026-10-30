#!/usr/bin/env python3
"""
Summary and config selection for the mixed tree/chain/general HPO over model and loss
(train_mixed3_7node_arch_hpo_job.sh).

Config directories: {hpo_root}/{arch}_{loss}_bs{batch}_lr{lr}, each holding
mixed_seed{seed}_ctx{ctx}_train20000 runs and fixed_naive_eval/{run}_eval/fixed_structures.

Summary mode (default), per config (mean/std over available seeds):
  - test TV at --context-len per structure (averaged over nodes), and on the nodes whose
    parent set is not shared with the other two graphs
  - held-out validation TV against the true CPT (val/tv_true): final value and minimum
Writes {hpo_root}/hpo_summary.csv.

Selection mode (--select-arch/--select-loss): prints "<lr> <batch>" of the config with the
lowest minimum val/tv_true for --select-seed, the stage-1 seed.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRUCTURES = ["tree", "chain", "general"]
UNSHARED_NODES = [("tree", 4), ("chain", 6), ("general", 5), ("general", 6)]
CONFIG_RE = re.compile(r"^(gpt2|theory)_(tv|ce)_bs(\d+)_lr([0-9.e-]+)$")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hpo-root", type=str, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1111, 2222, 3333])
    p.add_argument("--context-len", type=int, default=500)
    p.add_argument("--output-csv", type=str, default=None)
    p.add_argument("--select-arch", type=str, default=None, choices=["gpt2", "theory"])
    p.add_argument("--select-loss", type=str, default=None, choices=["tv", "ce"])
    p.add_argument("--select-seed", type=int, default=1111)
    return p.parse_args()


def config_dirs(root):
    for cfg_dir in sorted(p for p in root.iterdir() if p.is_dir() and CONFIG_RE.match(p.name)):
        arch, loss, batch, lr = CONFIG_RE.match(cfg_dir.name).groups()
        yield cfg_dir, {"arch": arch, "loss": loss, "batch": int(batch), "lr_str": lr}


def run_name(seed, context_len):
    return f"mixed_seed{seed}_ctx{context_len}_train20000"


def val_summary(metrics_csv):
    if not metrics_csv.exists():
        return None
    df = pd.read_csv(metrics_csv)
    if "val/tv_true" not in df.columns:
        return None
    val = df.loc[df["val/tv_true"].notna(), ["step", "val/tv_true"]]
    if val.empty:
        return None
    best = val.loc[val["val/tv_true"].idxmin()]
    return {"val_final": float(val["val/tv_true"].iloc[-1]),
            "val_min": float(best["val/tv_true"]), "val_min_step": int(best["step"]) + 1}


def node_means(csv_path, context_len):
    df = pd.read_csv(csv_path, usecols=["context_len", "target_index", "tv_model", "tv_naive", "tv_bayes"])
    df = df[df["context_len"] == context_len]
    return df.groupby("target_index")[["tv_model", "tv_naive", "tv_bayes"]].mean()


def seed_record(cfg_dir, seed, context_len):
    name = run_name(seed, context_len)
    record = {}
    eval_dir = cfg_dir / "fixed_naive_eval" / f"{name}_eval" / "fixed_structures"
    csvs = {s: eval_dir / f"eval_tv_{s}.csv" for s in STRUCTURES}
    if all(c.exists() for c in csvs.values()):
        means = {s: node_means(c, context_len) for s, c in csvs.items()}
        for s in STRUCTURES:
            record[f"tv_{s}"] = float(means[s]["tv_model"].mean())
            record[f"naive_{s}"] = float(means[s]["tv_naive"].mean())
            record[f"bayes_{s}"] = float(means[s]["tv_bayes"].mean())
        for s, t in UNSHARED_NODES:
            record[f"{s}_n{t}"] = float(means[s].loc[t, "tv_model"])
            record[f"bayes_{s}_n{t}"] = float(means[s].loc[t, "tv_bayes"])
    record.update(val_summary(cfg_dir / name / "logs" / "version_0" / "metrics.csv") or {})
    return record


def mean_std(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return np.nan, np.nan
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


def select(args, root):
    best = None
    for cfg_dir, cfg in config_dirs(root):
        if cfg["arch"] != args.select_arch or cfg["loss"] != args.select_loss:
            continue
        name = run_name(args.select_seed, args.context_len)
        val = val_summary(cfg_dir / name / "logs" / "version_0" / "metrics.csv")
        if val is None or not np.isfinite(val["val_min"]):
            print(f"skip {cfg_dir.name}: no validation metrics", file=sys.stderr)
            continue
        print(f"{cfg_dir.name}: val_min={val['val_min']:.5f} at step {val['val_min_step']}",
              file=sys.stderr)
        if best is None or val["val_min"] < best[0]:
            best = (val["val_min"], cfg)
    if best is None:
        raise SystemExit(f"No completed {args.select_arch}/{args.select_loss} configs under {root}")
    print(f"{best[1]['lr_str']} {best[1]['batch']}")


def summarize(args, root):
    rows = []
    for cfg_dir, cfg in config_dirs(root):
        per_seed = [seed_record(cfg_dir, s, args.context_len) for s in args.seeds
                    if (cfg_dir / run_name(s, args.context_len)).exists()]
        row = {"arch": cfg["arch"], "loss": cfg["loss"], "batch": cfg["batch"],
               "lr": float(cfg["lr_str"]), "n_seeds": len(per_seed)}
        keys = sorted({k for r in per_seed for k in r})
        for k in keys:
            m, sd = mean_std([r[k] for r in per_seed if k in r and np.isfinite(r[k])])
            row[k] = m
            if k.startswith("tv_") or (k.startswith("val_") and k != "val_min_step"):
                row[f"{k}_std"] = sd
        rows.append(row)

    if not rows:
        raise SystemExit(f"No config directories found under {root}")

    table = pd.DataFrame(rows).sort_values(["arch", "loss", "batch", "lr"])
    out = Path(args.output_csv) if args.output_csv else root / "hpo_summary.csv"
    table.to_csv(out, index=False)
    print(f"Saved: {out}")

    base_cols = [c for c in [f"{p}_{s}" for s in STRUCTURES for p in ("naive", "bayes")]
                 + [f"bayes_{s}_n{t}" for s, t in UNSHARED_NODES] if c in table.columns]
    if base_cols:
        print(f"\nBaselines at {args.context_len} examples:")
        print("  " + "  ".join(f"{c}={table[c].mean():.4f}" for c in base_cols))

    cols = ["arch", "loss", "batch", "lr", "n_seeds", "tv_tree", "tv_chain", "tv_general",
            "tree_n4", "chain_n6", "general_n5", "general_n6", "val_final", "val_min", "val_min_step"]
    cols = [c for c in cols if c in table.columns]
    print("\n" + table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main():
    args = parse_args()
    root = Path(args.hpo_root)
    if (args.select_arch is None) != (args.select_loss is None):
        raise SystemExit("--select-arch and --select-loss must be given together")
    if args.select_arch is not None:
        select(args, root)
    else:
        summarize(args, root)


if __name__ == "__main__":
    main()
