#!/usr/bin/env python3
"""Audit/reuse lag-family runs, select by validation only, and report the 50k HPO.

All run locations and subprocess executables are fixed below. No test scores enter
configuration selection. Compact evaluation CSVs retain the per-seed means needed
for the existing plots; old per-episode evaluations are reused without rewriting.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np
import pandas as pd
import yaml

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT / "runs/hpo/lagfamily_7nodes_50k"
LEGACY = PROJECT / "runs/lagfamily_7nodes_50k"
PYTHON = str(PROJECT / ".venv/bin/python")
GROUPS = list(itertools.product(("disjoint", "nested"), (2, 4), ("tv", "ce")))
GRID = list(itertools.product((16, 64), ("1e-4", "3e-4", "1e-3")))
SEEDS = (1111, 2222, 3333)
CONTEXTS = (1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500)
TV_COLS = ["tv_model", "tv_naive", "tv_bayes", "tv_union_bayes"]
SOURCE_JOBS = {(2, "tv"): 6136264, (2, "ce"): 6763342,
               (4, "tv"): 7249074, (4, "ce"): 7249075}


def run_name(seed):
    return f"mixed_seed{seed}_ctx500_train20000"


def config_dir(family, layers, loss, batch, lr):
    return ROOT / family / f"theory{layers}L" / f"theory_{loss}_bs{batch}_lr{lr}"


def legacy_dir(family, layers, loss):
    prefix = "theory" if layers == 2 else "theory4L"
    return LEGACY / family / f"{prefix}_{loss}_bs64_lr1e-3"


def structures(family):
    return ("lag1", "lag2", "lag3") if family == "disjoint" else ("lag1", "lag12", "lag123")


def inspect_training(cfg, seed, family, layers, loss, lr, arch="theory"):
    log = cfg / run_name(seed) / "logs/version_0"
    if not (log / "checkpoints/best.ckpt").is_file():
        raise ValueError(f"Missing checkpoint: {log}")
    hp = yaml.safe_load((log / "hparams.yaml").read_text())
    if arch not in ("theory", "gpt2"):
        raise ValueError(f"Unsupported architecture: {arch}")
    theory = arch == "theory"
    expected = {"arch": arch, "graph_family": family, "n_layer": layers,
                "n_head": 1 if theory else 8, "n_embd": 30 if theory else 256,
                "mask_value": -1 if theory else 0, "dropout": 0.0 if theory else 0.1,
                "input_dim": 8, "disable_causal": True,
                "max_steps": 50000, "max_seq_len": 501, "init_lr": float(lr),
                "warmup_steps": 2000, "min_lr": 1e-6, "weight_decay": 0.01,
                "loss_type": "l1" if loss == "tv" else "ce"}
    for key, value in expected.items():
        # Older mixed paper-family checkpoints predate the graph_family field.
        actual = hp.get(key, "paper" if key == "graph_family" else None)
        if actual != value:
            raise ValueError(f"{log}: {key}={actual!r}, expected {value!r}")
    df = pd.read_csv(log / "metrics.csv")
    val = df.loc[df["val/tv_true"].notna(), ["step", "val/tv_true"]].copy()
    val["step"] += 1
    if val.empty or int(val["step"].max()) != 50000:
        raise ValueError(f"Training did not complete 50k validation: {log}")
    if not np.isfinite(val["val/tv_true"]).all():
        raise ValueError(f"Non-finite validation: {log}")
    if set(val["step"].astype(int)) != set(range(1000, 50001, 1000)):
        raise ValueError(f"Unexpected validation schedule: {log}")
    best = val.loc[val["val/tv_true"].idxmin()]
    at40 = float(val.loc[val["step"] == 40000, "val/tv_true"].iloc[-1])
    final = float(val["val/tv_true"].iloc[-1])
    return {"val_min": float(best["val/tv_true"]), "val_min_step": int(best["step"]),
            "val_40k": at40, "val_50k": final, "val_improvement_40k_to_50k": at40 - final}


def inspect_evaluation(cfg, seed, family):
    directory = cfg / "fixed_naive_eval" / f"{run_name(seed)}_eval/fixed_structures"
    for name in structures(family):
        path = directory / f"eval_tv_{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open() as handle:
            columns = next(csv.reader(handle))
        if not set(TV_COLS).issubset(columns):
            raise ValueError(f"Missing baseline columns in {path}")
        if "num_episodes" in columns:
            df = pd.read_csv(path)
            pairs = list(zip(df.context_len, df.target_index))
            if len(pairs) != 77 or set(pairs) != set(itertools.product(CONTEXTS, range(7))):
                raise ValueError(f"Incomplete compact evaluation: {path}")
            if not (df.num_episodes == 5000).all() or not np.isfinite(df[TV_COLS]).all().all():
                raise ValueError(f"Invalid compact evaluation: {path}")
        else:
            with path.open("rb") as handle:
                handle.seek(max(0, path.stat().st_size - 4096))
                last = handle.read().decode().splitlines()[-1]
            row = dict(zip(columns, next(csv.reader([last]))))
            if tuple(int(row[k]) for k in ("context_len", "target_index", "episode")) != (500, 6, 4999):
                raise ValueError(f"Incomplete legacy evaluation: {path}")


def link_owned(source, target):
    if target.is_symlink() or target.exists():
        if target.resolve() != source.resolve():
            raise ValueError(f"Refusing to replace {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source, target_is_directory=True)


def prepare(dry_run):
    records = []
    for family, layers, loss in GROUPS:
        src = legacy_dir(family, layers, loss)
        dst = config_dir(family, layers, loss, 64, "1e-3")
        for seed in SEEDS:
            vals = inspect_training(src, seed, family, layers, loss, "1e-3")
            inspect_evaluation(src, seed, family)
            task = (0 if family == "disjoint" else 3) + SEEDS.index(seed)
            source_log = PROJECT / f"slurm_log/slurm_mixed3_lagfamily_{SOURCE_JOBS[layers, loss]}_{task}.out"
            with source_log.open() as handle:
                header = handle.read(12000)
            required = [f"--graph-family {family}", "--batch-size 64", "--context-len 500",
                        "--train-step 50000", "--init-lr 1e-3", "--no-worker-seed",
                        "--val-batches 48", "--val-batch-size 64", "--val-every 1000",
                        f"--seed {seed}", "--train-size 20000", "--test-size 5000"]
            if not all(value in header for value in required):
                raise ValueError(f"Incompatible source invocation: {source_log}")
            records.append({"family": family, "layers": layers, "loss": loss, "seed": seed,
                            "source": str(src), "source_log": str(source_log), **vals})
            if not dry_run:
                link_owned(src / run_name(seed), dst / run_name(seed))
                rel = Path("fixed_naive_eval") / f"{run_name(seed)}_eval"
                link_owned(src / rel, dst / rel)
    if not dry_run:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "reuse_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Validated {len(records)} reusable runs; 40 new stage-1 trainings, up to 16 stage-2 trainings.")


def select():
    selected = []
    candidates = []
    for group, (family, layers, loss) in enumerate(GROUPS):
        group_rows = []
        for batch, lr in GRID:
            cfg = config_dir(family, layers, loss, batch, lr)
            values = inspect_training(cfg, 1111, family, layers, loss, lr)
            row = {"group": group, "family": family, "layers": layers, "loss": loss,
                   "batch": batch, "lr": lr, "config": str(cfg), **values}
            candidates.append(row)
            group_rows.append(row)
        # Deterministic ties follow GRID order. Selection never reads test data.
        winner = min(group_rows, key=lambda row: row["val_min"])
        selected.append(winner)
        print(f"Selected {family} {layers}L {loss}: bs{winner['batch']} lr{winner['lr']}; "
              f"val={winner['val_min']:.6f} at {winner['val_min_step']}")
    pd.DataFrame(candidates).to_csv(ROOT / "stage1_validation.csv", index=False)
    (ROOT / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")


def selection():
    rows = json.loads((ROOT / "selection.json").read_text())
    if len(rows) != len(GROUPS):
        raise ValueError("Incomplete selection manifest")
    for group, row in enumerate(rows):
        if (row["family"], row["layers"], row["loss"]) != GROUPS[group]:
            raise ValueError("Wrong selection group")
        if (row["batch"], row["lr"]) not in GRID:
            raise ValueError("Selected hyperparameters are outside the fixed grid")
    return rows


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = selection()
    result_rows = []
    for row in rows:
        family, layers, loss = row["family"], row["layers"], row["loss"]
        cfg = config_dir(family, layers, loss, row["batch"], row["lr"])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for seed in SEEDS:
            vals = inspect_training(cfg, seed, family, layers, loss, row["lr"])
            inspect_evaluation(cfg, seed, family)
            result = {"family": family, "layers": layers, "loss": loss,
                      "batch": row["batch"], "lr": row["lr"], "seed": seed, **vals}
            metrics = pd.read_csv(cfg / run_name(seed) / "logs/version_0/metrics.csv")
            val = metrics.dropna(subset=["val/tv_true"])
            ax.plot(val.step + 1, val["val/tv_true"], label=f"Seed {seed}")
            for structure in structures(family):
                path = cfg / "fixed_naive_eval" / f"{run_name(seed)}_eval/fixed_structures/eval_tv_{structure}.csv"
                df = pd.read_csv(path, usecols=["context_len", "target_index"] + TV_COLS)
                means = df[df.context_len == 500].groupby("target_index")[TV_COLS].mean().mean()
                result.update({f"{structure}_{key}": float(value) for key, value in means.items()})
            result_rows.append(result)
        ax.set(xlabel="Training steps", ylabel="Validation TV",
               title=f"{family}, theory {layers}L, {loss.upper()}: selected configuration")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(ROOT / f"validation_{family}_{layers}L_{loss}.png", dpi=180)
        plt.close(fig)
    pd.DataFrame(result_rows).to_csv(ROOT / "selected_results_per_seed.csv", index=False)
    for family in ("disjoint", "nested"):
        args = []
        for row in rows:
            if row["family"] != family:
                continue
            cfg = config_dir(family, row["layers"], row["loss"], row["batch"], row["lr"])
            args += ["--run", f"Theory {row['layers']}L/1H, {row['loss'].upper()}", str(cfg / "fixed_naive_eval")]
        command = [PYTHON, str(PROJECT / "plot_random_dag_compare.py"), *args,
                   "--run-prefix", "mixed", "--run-suffix", "ctx500_train20000",
                   "--graph-family", family, "--show-union", "--seeds", "1111", "2222", "3333",
                   "--output-dir", str(ROOT), "--tag", f"_{family}_hpo",
                   "--title", f"Mixed {family} (7 Nodes), family-specific HPO: 2L/4L, TV/CE"]
        print("Command: " + shlex.join(command), flush=True)
        subprocess.run(command, check=True, cwd=PROJECT, timeout=900)
    print("Done: " + str(ROOT), flush=True)


def verify_compact():
    import torch
    from data import get_graph_family, compile_template_from_structure, init_graph_params_uniform
    from utils.evaluate import EvalSpec, evaluate_tv_over_context_with_baselines

    class FixedModel(torch.nn.Module):
        def forward(self, x):
            return torch.full((x.shape[0],), -0.4, device=x.device)

    # Uneven inference batches, roots, unseen parent configurations and m=0 are covered.
    with tempfile.TemporaryDirectory(prefix="compact-check-", dir=os.environ["TMPDIR"]) as temporary:
        for family in ("disjoint", "nested"):
            graphs, names = get_graph_family(family, 7, seed=42)
            templates = [compile_template_from_structure(graph) for graph in graphs]
            union = [np.unique(np.concatenate([t.parent_idx[j] for t in templates])) for j in range(7)]
            for template, name in zip(templates, names):
                params = init_graph_params_uniform(template, num_graphs=19, seed=42)
                paths = [Path(temporary) / f"{family}_{name}_{mode}.csv" for mode in ("raw", "compact")]
                for compact, path in zip((False, True), paths):
                    spec = EvalSpec(context_lens=[0, 1, 5], num_episodes=13, seed=123,
                                    output_csv=str(path), device="cpu", infer_batch_size=5,
                                    mask_value=-1, summary_only=compact)
                    evaluate_tv_over_context_with_baselines(FixedModel(), template, params, spec, union)
                raw = pd.read_csv(paths[0]).groupby(["context_len", "target_index"])[TV_COLS].mean()
                compact = pd.read_csv(paths[1]).set_index(["context_len", "target_index"])
                np.testing.assert_allclose(compact[TV_COLS].sort_index(), raw.sort_index(), rtol=1e-12, atol=1e-12)
                assert (compact.num_episodes == 13).all()
        print("PASS: compact and full evaluation agree on all six graphs, including empty contexts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "check", "eval-check", "select", "selected", "report", "verify-compact"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--family", choices=["disjoint", "nested"])
    parser.add_argument("--layers", type=int, choices=[2, 4])
    parser.add_argument("--loss", choices=["tv", "ce"])
    parser.add_argument("--batch", type=int, choices=[16, 64])
    parser.add_argument("--lr", choices=["1e-4", "3e-4", "1e-3"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--group", type=int, choices=range(8))
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.dry_run)
    elif args.mode == "select":
        select()
    elif args.mode == "selected":
        if args.group is None:
            parser.error("--group is required")
        row = selection()[args.group]
        print(f"{row['lr']} {row['batch']}")
    elif args.mode == "report":
        report()
    elif args.mode == "verify-compact":
        verify_compact()
    else:
        required = (args.family, args.layers, args.loss, args.batch, args.lr, args.seed)
        if any(value is None for value in required):
            parser.error("family, layers, loss, batch, lr and seed are required")
        cfg = config_dir(args.family, args.layers, args.loss, args.batch, args.lr)
        run = cfg / run_name(args.seed)
        if args.mode == "check":
            if not run.exists():
                raise SystemExit(3)
            print(json.dumps(inspect_training(cfg, args.seed, args.family, args.layers, args.loss, args.lr)))
        else:
            directory = cfg / "fixed_naive_eval" / f"{run_name(args.seed)}_eval"
            if not directory.exists():
                raise SystemExit(3)
            inspect_evaluation(cfg, args.seed, args.family)
            print("Evaluation complete")


if __name__ == "__main__":
    main()
