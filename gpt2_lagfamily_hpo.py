#!/usr/bin/env python3
"""Validation-selected GPT-2 12L HPO on disjoint/nested, with three-seed reports."""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import numpy as np
import pandas as pd
import yaml

import lagfamily_hpo as theory

PROJECT = theory.PROJECT
ROOT = PROJECT / "runs/hpo/lagfamily_gpt2_7nodes_50k"
GROUPS = list(itertools.product(("disjoint", "nested"), ("tv", "ce")))
GRID, SEEDS = theory.GRID, theory.SEEDS


def config_dir(family, loss, batch, lr):
    return ROOT / family / f"gpt2_{loss}_bs{batch}_lr{lr}"


def inspect(cfg, seed, family, loss, lr):
    return theory.inspect_training(cfg, seed, family, 12, loss, lr, arch="gpt2")


def selection():
    rows = json.loads((ROOT / "selection.json").read_text())
    if len(rows) != len(GROUPS):
        raise ValueError("Incomplete GPT-2 selection")
    for group, row in enumerate(rows):
        if (row["family"], row["loss"]) != GROUPS[group] or row["group"] != group:
            raise ValueError("Incorrect selection group")
        if (row["batch"], row["lr"]) not in GRID:
            raise ValueError("Selection is outside the fixed grid")
        if row["arch"] != "gpt2" or row["layers"] != 12:
            raise ValueError("Wrong selection architecture")
    return rows


def mixed_comparisons():
    """Select existing mixed-family settings using seed-1111 validation only."""
    result = []
    for arch, layers in (("theory", 2), ("theory", 4), ("gpt2", 12)):
        name = "mixed3_7nodes_theory4L_50k" if layers == 4 else "mixed3_7nodes_arch_50k"
        for loss in ("tv", "ce"):
            candidates = []
            for batch, lr in GRID:
                cfg = PROJECT / "runs/hpo" / name / f"{arch}_{loss}_bs{batch}_lr{lr}"
                values = theory.inspect_training(cfg, 1111, "paper", layers, loss, lr, arch=arch)
                candidates.append((values["val_min"], cfg, lr))
            _, cfg, lr = min(candidates, key=lambda item: item[0])
            for seed in SEEDS:
                theory.inspect_training(cfg, seed, "paper", layers, loss, lr, arch=arch)
                # The shared lag-family inspector covers lag names; paper has its own names.
                for graph in ("tree", "chain", "general"):
                    path = cfg / "fixed_naive_eval" / f"{theory.run_name(seed)}_eval/fixed_structures/eval_tv_{graph}.csv"
                    with path.open("rb") as handle:
                        header = handle.readline().decode().strip().split(",")
                        handle.seek(max(0, path.stat().st_size - 4096))
                        last = handle.read().decode().splitlines()[-1].split(",")
                    if not set(theory.TV_COLS).issubset(header) or last[:3] != ["500", "6", "4999"]:
                        raise ValueError(f"Incomplete paper evaluation: {path}")
            label = f"GPT-2 12L/8H, {loss.upper()}" if arch == "gpt2" else f"Theory {layers}L/1H, {loss.upper()}"
            result.append((label, cfg / "fixed_naive_eval"))
    return result


def theory_comparisons(family):
    result = []
    for row in theory.selection():
        if row["family"] != family:
            continue
        cfg = theory.config_dir(family, row["layers"], row["loss"], row["batch"], row["lr"])
        for seed in SEEDS:
            theory.inspect_training(cfg, seed, family, row["layers"], row["loss"], row["lr"])
            theory.inspect_evaluation(cfg, seed, family)
        result.append((f"Theory {row['layers']}L/1H, {row['loss'].upper()}", cfg / "fixed_naive_eval"))
    if len(result) != 4:
        raise ValueError(f"Missing theory comparisons for {family}")
    return result


def prepare():
    free = shutil.disk_usage(PROJECT).free
    if free < 8 * 1024**3:
        raise ValueError(f"Need 8 GiB free for checkpoints, found {free / 1024**3:.2f}")
    mixed_comparisons()
    for family in ("disjoint", "nested"):
        theory_comparisons(family)
    for family, loss in GROUPS:
        for batch, lr in GRID:
            cfg = config_dir(family, loss, batch, lr)
            for seed in SEEDS:
                if (cfg / theory.run_name(seed)).exists():
                    inspect(cfg, seed, family, loss, lr)
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = {"arch": "gpt2", "layers": 12, "heads": 8, "width": 256,
            "dropout": 0.1, "mask_value": 0, "groups": GROUPS, "grid": GRID,
            "seeds": SEEDS, "steps": 50000, "context": 500, "worker_seed": False,
            "stage1_trainings": 24, "stage2_new_trainings": 8,
            "stage2_evaluations": 12, "selection": "seed 1111 minimum validation TV",
            "free_bytes_at_prepare": free}
    (ROOT / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print("PASS: existing mixed and lag-family references complete; storage sufficient.")
    print("Plan: 24 HPO trainings, 8 extra-seed trainings, 12 selected evaluations.")


def select():
    candidates, selected = [], []
    for group, (family, loss) in enumerate(GROUPS):
        group_rows = []
        for batch, lr in GRID:
            cfg = config_dir(family, loss, batch, lr)
            row = {"group": group, "family": family, "arch": "gpt2", "layers": 12,
                   "loss": loss, "batch": batch, "lr": lr, "config": str(cfg),
                   **inspect(cfg, 1111, family, loss, lr)}
            group_rows.append(row)
        candidates.extend(group_rows)
        winner = min(group_rows, key=lambda row: row["val_min"])
        selected.append(winner)
        print(f"Selected {family} {loss}: bs{winner['batch']} lr{winner['lr']}, val={winner['val_min']:.6f}")
    pd.DataFrame(candidates).to_csv(ROOT / "stage1_validation.csv", index=False)
    (ROOT / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")


def smoke_check():
    for family, loss in GROUPS:
        cfg = Path(os.environ["TMPDIR"]) / "smoke" / family / loss
        log = cfg / "mixed_seed1111_ctx500_train20000/logs/version_0"
        hp = yaml.safe_load((log / "hparams.yaml").read_text())
        expected = {"arch": "gpt2", "n_layer": 12, "n_head": 8, "n_embd": 256,
                    "dropout": 0.1, "mask_value": 0, "graph_family": family,
                    "max_steps": 20, "loss_type": "l1" if loss == "tv" else "ce"}
        if any(hp.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Wrong smoke hyperparameters: {log}")
        val = pd.read_csv(log / "metrics.csv").dropna(subset=["val/tv_true"])
        if set(val.step + 1) != {10, 20} or not np.isfinite(val["val/tv_true"]).all():
            raise ValueError(f"Incomplete or non-finite smoke training: {log}")
        for graph in theory.structures(family):
            df = pd.read_csv(cfg / "eval" / f"eval_tv_{graph}.csv")
            pairs = list(zip(df.context_len, df.target_index))
            if len(pairs) != 21 or set(pairs) != set(itertools.product((1, 50, 500), range(7))):
                raise ValueError(f"Incomplete smoke evaluation: {cfg} {graph}")
            if not (df.num_episodes == 13).all() or not np.isfinite(df[theory.TV_COLS]).all().all():
                raise ValueError(f"Invalid smoke evaluation: {cfg} {graph}")
    print("PASS: GPT-2 training, checkpoint reload and union-parent evaluation for all four groups.")


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = selection()
    records = []
    plots = {"paper": mixed_comparisons()}
    for family in ("disjoint", "nested"):
        plots[family] = theory_comparisons(family)
    for row in rows:
        family, loss = row["family"], row["loss"]
        cfg = config_dir(family, loss, row["batch"], row["lr"])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for seed in SEEDS:
            values = inspect(cfg, seed, family, loss, row["lr"])
            theory.inspect_evaluation(cfg, seed, family)
            record = {**row, "seed": seed, **values}
            val = pd.read_csv(cfg / theory.run_name(seed) / "logs/version_0/metrics.csv").dropna(subset=["val/tv_true"])
            ax.plot(val.step + 1, val["val/tv_true"], label=f"Seed {seed}")
            for graph in theory.structures(family):
                path = cfg / "fixed_naive_eval" / f"{theory.run_name(seed)}_eval/fixed_structures/eval_tv_{graph}.csv"
                df = pd.read_csv(path)
                means = df.loc[df.context_len == 500, theory.TV_COLS].mean()
                record.update({f"{graph}_{key}": float(value) for key, value in means.items()})
            records.append(record)
        ax.set(xlabel="Training steps", ylabel="Validation TV", title=f"{family}, GPT-2 12L, {loss.upper()}: selected configuration")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(ROOT / f"validation_{family}_gpt2_{loss}.png", dpi=180)
        plt.close(fig)
        plots[family].append((f"GPT-2 12L/8H, {loss.upper()}", cfg / "fixed_naive_eval"))
    pd.DataFrame(records).to_csv(ROOT / "selected_results_per_seed.csv", index=False)
    for family, runs in plots.items():
        command = [theory.PYTHON, str(PROJECT / "plot_random_dag_compare.py")]
        for label, path in runs:
            command += ["--run", label, str(path)]
        tag = "mixed3" if family == "paper" else family
        command += ["--run-prefix", "mixed", "--run-suffix", "ctx500_train20000",
                    "--graph-family", family, "--num-nodes", "7", "--zoom-min", "50",
                    "--show-union", "--seeds", "1111", "2222", "3333",
                    "--output-dir", str(ROOT), "--tag", f"_{tag}_2L4L_gpt2_12L_hpo",
                    "--title", f"Mixed {tag} (7 Nodes), HPO: theory 2L/4L and GPT-2 12L, TV/CE"]
        print("Command: " + shlex.join(command), flush=True)
        subprocess.run(command, check=True, cwd=PROJECT, timeout=900)
        graphs = ("chain", "tree", "general") if family == "paper" else theory.structures(family)
        for index, (label, path) in enumerate(runs):
            for graph in graphs:
                panel = [theory.PYTHON, str(PROJECT / "plot_eval_random_dag.py"),
                         "--output-dir", str(path), "--figure-dir", str(ROOT / "paper_layout" / tag / f"model_{index}"),
                         "--run-prefix", "mixed", "--run-suffix", "ctx500_train20000",
                         "--num-nodes", "7", "--seeds", "1111", "2222", "3333",
                         "--eval-type", "fixed", "--structure", graph, "--show-union",
                         "--model-marker", "D" if "CE" in label else "o",
                         "--title", f"{tag}, 7 nodes\n{label}: {graph}"]
                print("Command: " + shlex.join(panel), flush=True)
                subprocess.run(panel, check=True, cwd=PROJECT, timeout=900)
    print("Done: " + str(ROOT), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "smoke-check", "check", "eval-check", "select", "selected", "report"])
    parser.add_argument("--family", choices=["disjoint", "nested"])
    parser.add_argument("--loss", choices=["tv", "ce"])
    parser.add_argument("--batch", type=int, choices=[16, 64])
    parser.add_argument("--lr", choices=["1e-4", "3e-4", "1e-3"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--group", type=int, choices=range(4))
    args = parser.parse_args()
    if args.mode in ("prepare", "smoke-check", "select", "report"):
        {"prepare": prepare, "smoke-check": smoke_check, "select": select, "report": report}[args.mode]()
    elif args.mode == "selected":
        if args.group is None:
            parser.error("--group is required")
        row = selection()[args.group]
        print(f"{row['lr']} {row['batch']}")
    else:
        if any(value is None for value in (args.family, args.loss, args.batch, args.lr, args.seed)):
            parser.error("family, loss, batch, lr and seed are required")
        cfg = config_dir(args.family, args.loss, args.batch, args.lr)
        if args.mode == "check":
            if not (cfg / theory.run_name(args.seed)).exists():
                raise SystemExit(3)
            print(json.dumps(inspect(cfg, args.seed, args.family, args.loss, args.lr)))
        else:
            if not (cfg / "fixed_naive_eval" / f"{theory.run_name(args.seed)}_eval").exists():
                raise SystemExit(3)
            theory.inspect_evaluation(cfg, args.seed, args.family)
            print("Evaluation complete")


if __name__ == "__main__":
    main()
