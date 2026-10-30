#!/usr/bin/env python3
"""
Summary and config selection for the random-DAG HPO (train_random_dag_7node_hpo_job.sh).

Config directories: {hpo_root}/{arch}_{loss}_bs{batch}_lr{lr}, each holding
rdag_seed{seed}_{run_suffix} runs from train_random_dag.py.

Summary mode (default), per config (mean/std over available seeds):
  - test TV at --context-len on the random test DAGs and on tree/chain/general
    (averaged over target nodes and episodes)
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
CONFIG_RE = re.compile(r"^(gpt2|theory)_(tv|ce)_bs(\d+)_lr([0-9.e-]+)$")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hpo-root", type=str, required=True)
    p.add_argument("--run-suffix", type=str, default="7nodes_p=0.7to1.0_ctx500")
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


def mean_tv(csv_paths, context_len):
    frames = [
        pd.read_csv(c, usecols=["context_len", "tv_model", "tv_naive", "tv_bayes"])
        for c in csv_paths
    ]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["context_len"] == context_len]
    return df[["tv_model", "tv_naive", "tv_bayes"]].mean()


def seed_record(cfg_dir, run_name, context_len):
    eval_dir = cfg_dir / f"{run_name}_eval"
    rdag_csvs = sorted((eval_dir / "random_dags").glob("eval_tv_dag*.csv"))
    fixed_csvs = {s: eval_dir / "fixed_structures" / f"eval_tv_{s}.csv" for s in STRUCTURES}
    record = {}
    if rdag_csvs:
        m = mean_tv(rdag_csvs, context_len)
        record.update({"tv_random": m["tv_model"], "naive_random": m["tv_naive"],
                       "bayes_random": m["tv_bayes"]})
    for s, c in fixed_csvs.items():
        if c.exists():
            m = mean_tv([c], context_len)
            record.update({f"tv_{s}": m["tv_model"], f"naive_{s}": m["tv_naive"],
                           f"bayes_{s}": m["tv_bayes"]})
    record.update(val_summary(cfg_dir / run_name / "logs" / "version_0" / "metrics.csv") or {})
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
        run_name = f"rdag_seed{args.select_seed}_{args.run_suffix}"
        val = val_summary(cfg_dir / run_name / "logs" / "version_0" / "metrics.csv")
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
        per_seed = []
        for seed in args.seeds:
            run_name = f"rdag_seed{seed}_{args.run_suffix}"
            if (cfg_dir / run_name).exists():
                per_seed.append(seed_record(cfg_dir, run_name, args.context_len))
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

    base_cols = [c for c in ["naive_random", "bayes_random", "naive_tree", "bayes_tree",
                             "naive_chain", "bayes_chain", "naive_general", "bayes_general"]
                 if c in table.columns]
    if base_cols:
        print(f"\nBaselines at {args.context_len} examples:")
        print("  " + "  ".join(f"{c}={table[c].mean():.4f}" for c in base_cols))

    cols = ["arch", "loss", "batch", "lr", "n_seeds", "tv_random", "tv_tree", "tv_chain",
            "tv_general", "val_final", "val_min", "val_min_step"]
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
