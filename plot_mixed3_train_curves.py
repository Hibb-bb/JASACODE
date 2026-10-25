#!/usr/bin/env python3
"""
Compare smoothed training-loss curves of several mixed tree/chain/general runs.

Each --run is LABEL=DIR, where DIR holds mixed_seed*_ctx500_train20000/logs/
version_0/metrics.csv for every seed. The curve is a rolling mean over
--window steps per seed, then averaged across seeds.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def get_args():
    p = argparse.ArgumentParser(
        description="Smoothed training-loss curves for mixed-graph runs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--run", action="append", required=True, metavar="LABEL=DIR")
    p.add_argument("--window", type=int, default=2000, help="Smoothing window in steps")
    p.add_argument("--output", required=True)
    return p.parse_args()


def load_seed(metrics_csv: Path, window: int) -> pd.DataFrame:
    df = pd.read_csv(metrics_csv)
    loss = df.dropna(subset=["train/loss_step"]).groupby("step")["train/loss_step"].mean()
    lr = df.dropna(subset=["train/lr"]).groupby("step")["train/lr"].mean()
    out = pd.DataFrame({"loss": loss}).join(lr.rename("lr"), how="left")
    log_every = int(np.median(np.diff(out.index.values)))
    out["smooth"] = out["loss"].rolling(max(1, window // log_every), min_periods=1).mean()
    return out


def main():
    args = get_args()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    rows = []
    for spec in args.run:
        label, run_dir = spec.split("=", 1)
        seeds = sorted(Path(run_dir).glob("mixed_seed*_ctx500_train20000/logs/version_0/metrics.csv"))
        curves = [load_seed(path, args.window) for path in seeds]
        steps = curves[0].index.values
        smooth = np.vstack([c["smooth"].reindex(steps).values for c in curves])
        mean, std = np.nanmean(smooth, axis=0), np.nanstd(smooth, axis=0)
        line, = axes[0].plot(steps, mean, label=f"{label} ({len(seeds)} seeds)")
        axes[0].fill_between(steps, mean - std, mean + std, color=line.get_color(), alpha=0.2)
        axes[1].plot(steps, curves[0]["lr"].reindex(steps).values, color=line.get_color(), label=label)

        total = steps[-1]
        def at(frac):
            return float(mean[np.searchsorted(steps, frac * total, side="right") - 1])
        rows.append({
            "run": label,
            "seeds": len(seeds),
            "steps": int(total) + 1,
            "loss@25%": at(0.25),
            "loss@50%": at(0.50),
            "loss@80%": at(0.80),
            "loss@100%": at(1.0),
            "drop in last 20%": 1 - at(1.0) / at(0.80),
        })

    axes[0].set_xlabel("training step")
    axes[0].set_ylabel(f"training L1 loss (rolling mean, {args.window} steps)")
    axes[0].set_title("Training loss (fresh batches each step)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=10)
    axes[1].set_xlabel("training step")
    axes[1].set_ylabel("learning rate")
    axes[1].set_title("Learning-rate schedule")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
