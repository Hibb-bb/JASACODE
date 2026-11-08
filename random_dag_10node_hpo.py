#!/usr/bin/env python3
"""Audit, validation-only selection and paper-layout reporting for 10-node random DAGs."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
import yaml

PROJECT = Path(__file__).resolve().parent
PYTHON = str(PROJECT / ".venv/bin/python")
ROOT = PROJECT / "runs/hpo/random_dag_10nodes_dense_50k"
REFERENCE = PROJECT / "runs/best/random_dag_10nodes_p0.7to1.0_ctx500"
GROUPS = list(itertools.product(("gpt2", "theory"), ("tv", "ce")))
GRID = list(itertools.product((16, 64), ("1e-4", "3e-4", "1e-3")))
SEEDS = (1111, 2222, 3333)
CONTEXTS = (1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500)
TV_COLS = ["tv_model", "tv_naive", "tv_bayes", "tv_union_bayes"]


def run_name(seed, nodes=10):
    return f"rdag_seed{seed}_{nodes}nodes_p=0.7to1.0_ctx500"


def config_dir(arch, loss, batch, lr):
    return ROOT / f"{arch}_{loss}_bs{batch}_lr{lr}"


def inspect_training(cfg, seed, arch, loss, batch, lr, *, nodes=10, smoke=False, legacy=False):
    run = cfg / run_name(seed, nodes)
    log = run / "logs/version_0"
    if not (log / "checkpoints/best.ckpt").is_file():
        raise ValueError(f"Missing checkpoint: {log}")
    hp = yaml.safe_load((log / "hparams.yaml").read_text())
    is_theory = arch == "theory"
    steps, warmup, interval = (20, 2, 10) if smoke else (50000, 2000, 1000)
    expected = {"arch": arch, "input_dim": nodes + 1, "n_layer": 2 if is_theory else 12,
                "n_head": 1 if is_theory else 8, "n_embd": (2 * nodes + 1) * 2 if is_theory else 256,
                "dropout": 0.0 if is_theory else 0.1, "disable_causal": True,
                "max_steps": steps, "max_seq_len": 501, "warmup_steps": warmup,
                "min_lr": 1e-6, "init_lr": float(lr), "weight_decay": 0.01,
                "loss_type": "l1" if loss == "tv" else "ce"}
    if not legacy:
        expected.update(mask_value=-1 if is_theory else 0, graph_family="random")
    for key, value in expected.items():
        if hp.get(key) != value:
            raise ValueError(f"{log}: {key}={hp.get(key)!r}, expected {value!r}")
    if not legacy:
        protocol = json.loads((run / "training_protocol.json").read_text())["args"]
        required = {"seed": seed, "batch_size": batch, "num_nodes": nodes,
                    "context_len": 500, "edge_prob": None, "edge_prob_min": 0.7,
                    "edge_prob_max": 1.0, "no_ensure_connected": False,
                    "val_seed": 424242, "val_every": interval,
                    "val_batches": 2 if smoke else 64,
                    "val_batch_size": 16 if smoke else 64,
                    "test_size": 13 if smoke else 5000,
                    "num_eval_dags": 2 if smoke else 20, "skip_eval": True}
        for key, value in required.items():
            if protocol.get(key) != value:
                raise ValueError(f"Training protocol mismatch: {run} {key}")
    df = pd.read_csv(log / "metrics.csv")
    val = df.dropna(subset=["val/tv_true"])[["step", "val/tv_true"]].copy()
    val["step"] += 1
    if set(val.step.astype(int)) != set(range(interval, steps + 1, interval)):
        raise ValueError(f"Incomplete validation schedule: {run}")
    if not np.isfinite(val["val/tv_true"]).all():
        raise ValueError(f"Nonfinite validation: {run}")
    best = val.loc[val["val/tv_true"].idxmin()]
    at40 = float(val.loc[val.step == (10 if smoke else 40000), "val/tv_true"].iloc[-1])
    final = float(val.iloc[-1]["val/tv_true"])
    return {"val_min": float(best["val/tv_true"]), "val_min_step": int(best.step),
            "val_40k": at40, "val_50k": final, "val_improvement_40k_to_50k": at40 - final}


def evaluation_files(cfg, seed, nodes=10, dags=20):
    directory = cfg / f"{run_name(seed, nodes)}_eval"
    random = sorted((directory / "random_dags").glob("eval_tv_dag*.csv"))
    indices = [int(re.search(r"dag(\d+)_", p.name)[1]) for p in random]
    if len(random) != dags or set(indices) != set(range(dags)):
        raise ValueError(f"Expected {dags} complete random DAGs in {directory}")
    fixed = [directory / f"fixed_structures/eval_tv_{g}.csv" for g in ("tree", "chain", "general")]
    return random, fixed


def inspect_evaluation(cfg, seed, *, nodes=10, smoke=False, legacy=False):
    random, fixed = evaluation_files(cfg, seed, nodes, 2 if smoke else 20)
    contexts = (1, 50, 500) if smoke else CONTEXTS
    count = 13 if smoke else 5000
    for path in random + fixed:
        with path.open() as handle:
            columns = next(csv.reader(handle))
        if legacy:
            with path.open("rb") as handle:
                handle.seek(max(0, path.stat().st_size - 4096))
                last = handle.read().decode().splitlines()[-1].split(",")
            if last[:3] != ["500", str(nodes - 1), "4999"] or not set(TV_COLS[:3]).issubset(columns):
                raise ValueError(f"Incomplete legacy evaluation: {path}")
            continue
        df = pd.read_csv(path)
        pairs = list(zip(df.context_len, df.target_index))
        expected = set(itertools.product(contexts, range(nodes)))
        if len(pairs) != len(expected) or set(pairs) != expected or not (df.num_episodes == count).all():
            raise ValueError(f"Incomplete compact evaluation: {path}")
        if not np.isfinite(df[TV_COLS]).all().all():
            raise ValueError(f"Nonfinite evaluation: {path}")
        np.testing.assert_allclose(df.tv_union_bayes, df.tv_naive, rtol=0, atol=1e-12)


def verify_compact():
    import torch
    from data import (get_mixed_graph_structures_10node, compile_template_from_structure,
                      init_graph_params_uniform, sample_random_dag)
    from utils.evaluate import EvalSpec, evaluate_tv_over_context_with_baselines

    class FixedModel(torch.nn.Module):
        def forward(self, x):
            return torch.full((x.shape[0],), -0.4, device=x.device)

    graphs = get_mixed_graph_structures_10node(seed=42)
    graphs += [sample_random_dag(10, .8, np.random.default_rng(19))]
    union = [np.arange(j) for j in range(10)]
    with tempfile.TemporaryDirectory(prefix="rdag10-compact-", dir=os.environ["TMPDIR"]) as temporary:
        for index, graph in enumerate(graphs):
            template = compile_template_from_structure(graph)
            params = init_graph_params_uniform(template, num_graphs=19, seed=42)
            for mask in (0, -1):
                paths = [Path(temporary) / f"{index}_{mask}_{mode}.csv" for mode in ("raw", "compact")]
                for compact, path in zip((False, True), paths):
                    spec = EvalSpec(context_lens=[0, 1, 5], num_episodes=13, seed=123,
                                    output_csv=str(path), device="cpu", infer_batch_size=5,
                                    mask_value=mask, summary_only=compact)
                    evaluate_tv_over_context_with_baselines(FixedModel(), template, params, spec, union)
                raw = pd.read_csv(paths[0]).groupby(["context_len", "target_index"])[TV_COLS].mean().sort_index()
                compact = pd.read_csv(paths[1]).set_index(["context_len", "target_index"]).sort_index()
                np.testing.assert_allclose(compact[TV_COLS], raw, rtol=0, atol=1e-12)
                np.testing.assert_allclose(compact.tv_union_bayes, compact.tv_naive, rtol=0, atol=1e-12)
                assert (compact.num_episodes == 13).all()
    print("PASS: 10-node compact/full means agree for both masks, empty contexts and uneven batches; union = Naive.")


def prepare():
    if shutil.disk_usage(PROJECT).free < 6 * 1024**3:
        raise ValueError("Need at least 6 GiB free for this bounded search")
    verify_compact()
    seven = PROJECT / "runs/hpo/random_dag_7nodes_dense_50k"
    audit = []
    for arch, loss in GROUPS:
        candidates = []
        for batch, lr in GRID:
            cfg = seven / f"{arch}_{loss}_bs{batch}_lr{lr}"
            vals = inspect_training(cfg, 1111, arch, loss, batch, lr, nodes=7, legacy=True)
            candidates.append((vals["val_min"], cfg, batch, lr))
        _, cfg, batch, lr = min(candidates, key=lambda item: item[0])
        for seed in SEEDS:
            inspect_training(cfg, seed, arch, loss, batch, lr, nodes=7, legacy=True)
            inspect_evaluation(cfg, seed, nodes=7, legacy=True)
        audit.append({"arch": arch, "loss": loss, "seven_node_config": str(cfg), "batch": batch, "lr": lr})
    for seed in SEEDS:
        inspect_evaluation(REFERENCE, seed, legacy=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "seven_node_reference_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("PASS: 7-node HPO and three-seed references, and original 10-node evaluation are complete.")


def select():
    candidates, selected = [], []
    for group, (arch, loss) in enumerate(GROUPS):
        rows = []
        for batch, lr in GRID:
            cfg = config_dir(arch, loss, batch, lr)
            rows.append({"group": group, "arch": arch, "loss": loss, "batch": batch, "lr": lr,
                         "config": str(cfg), **inspect_training(cfg, 1111, arch, loss, batch, lr)})
        candidates.extend(rows)
        winner = min(rows, key=lambda row: row["val_min"])
        selected.append(winner)
        print(f"Selected {arch}/{loss}: bs{winner['batch']} lr{winner['lr']}; val={winner['val_min']:.6f}")
    pd.DataFrame(candidates).to_csv(ROOT / "stage1_validation.csv", index=False)
    (ROOT / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")


def selection():
    rows = json.loads((ROOT / "selection.json").read_text())
    if len(rows) != 4:
        raise ValueError("Incomplete selection")
    for group, row in enumerate(rows):
        if row["group"] != group or (row["arch"], row["loss"]) != GROUPS[group] or (row["batch"], row["lr"]) not in GRID:
            raise ValueError("Invalid selection metadata")
    return rows


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = selection()
    records, comparison, commands = [], [], []
    for row in rows:
        arch, loss = row["arch"], row["loss"]
        cfg = config_dir(arch, loss, row["batch"], row["lr"])
        model_label = "GPT-2 12L/8H" if arch == "gpt2" else "Theory 2L/1H"
        label = f"{model_label}, {loss.upper()}"
        comparison += ["--run", label, str(cfg)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for seed in SEEDS:
            values = inspect_training(cfg, seed, arch, loss, row["batch"], row["lr"])
            inspect_evaluation(cfg, seed)
            record = {**row, "seed": seed, **values}
            metrics = pd.read_csv(cfg / run_name(seed) / "logs/version_0/metrics.csv")
            val = metrics.dropna(subset=["val/tv_true"])
            axes[0].plot(val.step + 1, val["val/tv_true"], label=f"Seed {seed}")
            late = val[val.step >= 39999]
            axes[1].plot(late.step + 1, late["val/tv_true"], marker="o", label=f"Seed {seed}")
            random, fixed = evaluation_files(cfg, seed)
            for name, paths in [("random", random)] + [(g, [p]) for g, p in zip(("tree", "chain", "general"), fixed)]:
                df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
                means = df.loc[df.context_len == 500, TV_COLS].mean()
                record.update({f"{name}_{key}": float(value) for key, value in means.items()})
            records.append(record)
        for ax, title in zip(axes, ("Full training", "Last 10k steps")):
            ax.set(xlabel="Training steps", ylabel="Validation TV", title=title)
            ax.grid(alpha=.3)
            ax.legend()
        fig.suptitle(f"Random DAG, 10 nodes: {label}")
        fig.tight_layout()
        fig.savefig(ROOT / f"validation_{arch}_{loss}.png", dpi=180)
        plt.close(fig)
        common = [PYTHON, str(PROJECT / "plot_eval_random_dag.py"), "--output-dir", str(cfg),
                  "--run-prefix", "rdag", "--run-suffix", "10nodes_p=0.7to1.0_ctx500",
                  "--num-nodes", "10", "--seeds", "1111", "2222", "3333", "--show-union",
                  "--union-fully-connected", "--model-marker", "D" if loss == "ce" else "o"]
        commands.append(common + ["--eval-type", "random_dags", "--title", f"Random DAG (10 nodes)\n{label}: held-out random DAGs"])
        for graph in ("chain", "tree", "general"):
            commands.append(common + ["--eval-type", "fixed", "--structure", graph,
                                      "--title", f"Random DAG (10 nodes)\n{label}: {graph.capitalize()}"])
    pd.DataFrame(records).to_csv(ROOT / "selected_results_per_seed.csv", index=False)
    commands.append([PYTHON, str(PROJECT / "summarize_random_dag_hpo.py"), "--hpo-root", str(ROOT),
                     "--run-suffix", "10nodes_p=0.7to1.0_ctx500", "--seeds", "1111", "2222", "3333"])
    commands.append([PYTHON, str(PROJECT / "plot_random_dag_hpo.py"), "--hpo-root", str(ROOT),
                     "--reference-dir", str(REFERENCE), "--run-suffix", "10nodes_p=0.7to1.0_ctx500",
                     "--num-nodes", "10", "--seeds", "1111", "2222", "3333"])
    commands.append([PYTHON, str(PROJECT / "plot_random_dag_compare.py"), *comparison,
                     "--run", "GPT-2 original TV", str(REFERENCE), "--run-prefix", "rdag",
                     "--run-suffix", "10nodes_p=0.7to1.0_ctx500", "--num-nodes", "10",
                     "--seeds", "1111", "2222", "3333", "--show-union", "--union-fully-connected",
                     "--output-dir", str(ROOT), "--tag", "_hpo_tvce", "--zoom-min", "50",
                     "--title", "Random-DAG training (10 nodes): GPT-2 12L and theory 2L, TV/CE, HPO"])
    for command in commands:
        print("Command: " + shlex.join(command), flush=True)
        subprocess.run(command, check=True, cwd=PROJECT, timeout=1200)
    print("Done: sixteen paper-layout figures, zoom/per-node comparison, HPO grid and validation curves.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "check", "eval-check", "select", "selected", "smoke-check", "report"])
    p.add_argument("--arch", choices=["gpt2", "theory"])
    p.add_argument("--loss", choices=["tv", "ce"])
    p.add_argument("--batch", type=int, choices=[16, 64])
    p.add_argument("--lr", choices=["1e-4", "3e-4", "1e-3"])
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--group", type=int, choices=range(4))
    args = p.parse_args()
    if args.mode in ("prepare", "select", "report"):
        {"prepare": prepare, "select": select, "report": report}[args.mode]()
    elif args.mode == "selected":
        if args.group is None:
            p.error("--group is required")
        row = selection()[args.group]
        print(f"{row['lr']} {row['batch']}")
    elif args.mode == "smoke-check":
        for arch, loss in GROUPS:
            cfg = Path(os.environ["TMPDIR"]) / "smoke" / arch / loss
            inspect_training(cfg, 1111, arch, loss, 16, "1e-4", smoke=True)
            inspect_evaluation(cfg, 1111, smoke=True)
        print("PASS: all four 10-node model/loss smoke trainings, checkpoint reloads and evaluations.")
    else:
        if any(v is None for v in (args.arch, args.loss, args.batch, args.lr, args.seed)):
            p.error("arch, loss, batch, lr and seed are required")
        cfg = config_dir(args.arch, args.loss, args.batch, args.lr)
        if args.mode == "check":
            if not (cfg / run_name(args.seed)).exists():
                raise SystemExit(3)
            print(json.dumps(inspect_training(cfg, args.seed, args.arch, args.loss, args.batch, args.lr)))
        else:
            if not (cfg / f"{run_name(args.seed)}_eval").exists():
                raise SystemExit(3)
            inspect_evaluation(cfg, args.seed)
            print("Evaluation complete")


if __name__ == "__main__":
    main()
