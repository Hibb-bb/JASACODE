#!/usr/bin/env python3
"""Frozen-checkpoint KL evaluation and complete rebuttal figure regeneration."""
from __future__ import annotations

import argparse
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

from utils.kl_metrics import binary_kl_metrics, kl_divergence_safe, KL_EPS

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT / "runs/kl/rebuttal_2026-11-11"
PYTHON = str(PROJECT / ".venv/bin/python")
SEEDS = (1111, 2222, 3333)
CONTEXTS = (1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500)
METHODS = ("model", "naive", "bayes", "union_bayes")
KEYS = ["context_len", "target_index"]


def command(script, args, timeout=14400):
    if script not in {"train_random_dag.py", "eval_fixed_structures.py", "plot_eval_random_dag.py", "plot_random_dag_compare.py"}:
        raise ValueError("Executable is not allowlisted")
    cmd = [PYTHON, str(PROJECT / script), *map(str, args)]
    print("Command: " + shlex.join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT, check=True, timeout=timeout)


def get_manifest():
    return json.loads((ROOT / "manifest.json").read_text())


def source_files(model, seed):
    base = Path(model["source"]) / f"{model['prefix']}_seed{seed}_{model['suffix']}_eval"
    files = sorted((base / "fixed_structures").glob("eval_tv_*.csv"))
    if model["random"]:
        random = sorted((base / "random_dags").glob("eval_tv_dag*.csv"))
        assert len(random) == 20, (base, len(random))
        files += random
    assert len(files) == (23 if model["random"] else 3), base
    return base, files


def numerical_checks():
    import torch
    from data import get_graph_family, compile_template_from_structure, init_graph_params_uniform
    from utils.evaluate import EvalSpec, evaluate_tv_over_context_with_baselines
    eps = KL_EPS
    np.testing.assert_allclose(kl_divergence_safe(np.array([.8]), np.array([.6])),
                               [.8*np.log(.8/.6)+.2*np.log(.2/.4)], atol=1e-14)
    np.testing.assert_allclose(kl_divergence_safe(np.array([0., 1.]), np.array([0., 1.])),
                               [-np.log1p(-eps)]*2, atol=1e-14)
    np.testing.assert_allclose(kl_divergence_safe(np.array([.5]), np.array([np.nan])), [0.])
    np.testing.assert_allclose(kl_divergence_safe(np.array([[1., 0., 0.]]), np.array([[np.nan]*3])), [np.log(3)])

    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.full((x.shape[0],), -.4, device=x.device)

    graph = get_graph_family("paper", 10, seed=42)[0][1]
    template = compile_template_from_structure(graph)
    params = init_graph_params_uniform(template, num_graphs=19, seed=42)
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"], prefix="kl-test-") as temp:
        for mask in (0, -1):
            frames = []
            for include, compact in ((False, False), (True, False), (True, True)):
                path = Path(temp) / f"{mask}_{include}_{compact}.csv"
                spec = EvalSpec(context_lens=[0, 1, 5], num_episodes=13, seed=123, output_csv=str(path),
                                device="cpu", infer_batch_size=5, mask_value=mask,
                                summary_only=compact, include_kl=include)
                evaluate_tv_over_context_with_baselines(Model(), template, params, spec,
                                                       [np.arange(j) for j in range(10)])
                frames.append(pd.read_csv(path))
            old, raw, compact = frames
            pd.testing.assert_frame_equal(old, raw[old.columns])
            cols = [c for c in raw if c.startswith(("tv_", "kl_"))]
            expected = raw.groupby(KEYS)[cols].mean().sort_index()
            np.testing.assert_allclose(expected, compact.set_index(KEYS).sort_index()[cols], atol=1e-12)
            np.testing.assert_allclose(raw.kl_naive, raw.kl_union_bayes, atol=1e-12)
            assert (compact.num_episodes == 13).all()
    print("PASS analytic KL, empty cells, clipping, both masks, raw/compact agreement and unchanged TV", flush=True)


def prepare():
    numerical_checks()
    import gpt2_lagfamily_hpo as lag
    models = []

    def add(suite, label, cfg, source, nodes=7, family="paper", random=False):
        prefix = "rdag" if random else "mixed"
        suffix = f"{nodes}nodes_p=0.7to1.0_ctx500" if random else "ctx500_train20000"
        ident = f"model_{sum(m['suite'] == suite for m in models)}"
        models.append(dict(suite=suite, label=label, config=str(cfg), source=str(source), nodes=nodes,
                           family=family, random=random, prefix=prefix, suffix=suffix,
                           destination=str(ROOT / suite / ident), id=ident))

    for label, source in lag.mixed_comparisons():
        add("mixed7", label, source.parent, source)
    for family in ("disjoint", "nested"):
        for label, source in lag.theory_comparisons(family):
            add(f"{family}7", label, source.parent, source, family=family)
        for row in lag.selection():
            if row["family"] == family:
                cfg = Path(row["config"])
                add(f"{family}7", f"GPT-2 12L/8H, {row['loss'].upper()}", cfg, cfg / "fixed_naive_eval", family=family)
    for nodes in (7, 10):
        if nodes == 7:
            rows = json.loads((PROJECT / "runs/hpo/random_dag_10nodes_dense_50k/seven_node_reference_audit.json").read_text())
            for row in rows:
                row["config"] = row["seven_node_config"]
        else:
            rows = json.loads((PROJECT / "runs/hpo/random_dag_10nodes_dense_50k/selection.json").read_text())
        for row in rows:
            label = "GPT-2 12L/8H" if row["arch"] == "gpt2" else "Theory 2L/1H"
            cfg = Path(row["config"])
            add(f"random{nodes}", f"{label}, {row['loss'].upper()}", cfg, cfg, nodes=nodes, random=True)
        cfg = PROJECT / f"runs/best/random_dag_{nodes}nodes_p0.7to1.0_ctx500"
        add(f"random{nodes}", "GPT-2 original TV", cfg, cfg, nodes=nodes, random=True)

    tasks = []
    for model in models:
        for seed in SEEDS:
            base, files = source_files(model, seed)
            run = f"{model['prefix']}_seed{seed}_{model['suffix']}"
            ckpt = Path(model["config"]) / run / "logs/version_0/checkpoints/best.ckpt"
            assert ckpt.is_file() and ckpt.stat().st_size > 0, ckpt
            hp = yaml.safe_load((ckpt.parent.parent / "hparams.yaml").read_text())
            raw = []
            for path in files:
                header = pd.read_csv(path, nrows=0).columns
                raw.append("p_hat_model" in header)
                assert ("p_true" in header and "p_hat_bayes" in header) or "num_episodes" in header, path
                if not model["random"] and raw[-1]:
                    assert "p_hat_union_bayes" in header, path
            assert len(set(raw)) == 1, base
            tasks.append(dict(index=len(tasks), model=model, seed=seed, checkpoint=str(ckpt),
                              arch=hp.get("arch", "gpt2"), loss="ce" if hp.get("loss_type") == "ce" else "tv",
                              mode="convert" if raw[0] else "infer", source=str(base),
                              destination=str(Path(model["destination"]) / f"{run}_eval")))
    manifest = dict(models=models, tasks=tasks, seeds=SEEDS, contexts=CONTEXTS, episodes=5000,
                    convention="KL(p_true || prediction), natural logs, clip 1e-6 then normalize, undefined -> uniform",
                    reference="Synthetic generating CPT; same per-episode reference for all methods",
                    selection="Frozen original validation-TV-selected checkpoints and HPO settings",
                    source_commit="00310cf", git_commit=os.environ["GIT_COMMIT"])
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    counts = {mode: sum(t["mode"] == mode for t in tasks) for mode in ("convert", "infer")}
    print(f"Prepared {len(models)} configurations / {len(tasks)} seed tasks: {counts}", flush=True)


def aggregate_raw(path, random):
    chunks = []
    for df in pd.read_csv(path, chunksize=200000):
        predictions = {name: df[f"p_hat_{name}"].values for name in METHODS[:3]}
        predictions["union_bayes"] = predictions["naive"] if random else df.p_hat_union_bayes.values
        for key, values in binary_kl_metrics(df.p_true.values, predictions).items():
            df[key] = values
        if random:
            df["tv_union_bayes"] = df.tv_naive
        cols = [c for c in df if c.startswith(("tv_", "kl_"))]
        df["num_episodes"] = 1
        chunks.append(df.groupby(KEYS)[["num_episodes", *cols]].sum())
    totals = pd.concat(chunks).groupby(level=[0, 1]).sum()
    for c in cols:
        totals[c] /= totals.num_episodes
    return totals.reset_index()


def validate_task(task, compare_tv=True):
    model = task["model"]
    base, files = source_files(model, task["seed"])
    dest = Path(task["destination"])
    discrepancies = []
    for source in files:
        path = dest / source.relative_to(base)
        df = pd.read_csv(path)
        pairs = list(zip(df.context_len, df.target_index))
        expected = set(itertools.product(CONTEXTS, range(model["nodes"])))
        assert len(pairs) == len(expected) and set(pairs) == expected, path
        assert (df.num_episodes == 5000).all(), path
        klcols = [f"kl_{m}" for m in METHODS]
        assert np.isfinite(df[klcols]).all().all() and (df[klcols] >= -1e-12).all().all(), path
        if model["random"]:
            np.testing.assert_allclose(df.kl_naive, df.kl_union_bayes, atol=1e-12)
        if compare_tv and task["mode"] == "infer":
            old = pd.read_csv(source).set_index(KEYS).sort_index()
            new = df.set_index(KEYS).sort_index()
            cols = [f"tv_{m}" for m in METHODS]
            # Same draws/batching; GPU rounding may differ across hardware.
            np.testing.assert_allclose(new[cols], old[cols], rtol=0, atol=2e-5, err_msg=str(source))
            discrepancies.append(float(np.abs(new[cols] - old[cols]).to_numpy().max()))
    return max(discrepancies, default=0.)


def inference(task, smoke=False):
    model = task["model"]
    dest = Path(task["destination"])
    contexts = [1, 50, 500] if smoke else CONTEXTS
    count = 13 if smoke else 5000
    if model["random"]:
        run = dest.name.removesuffix("_eval")
        args = ["--num-nodes", model["nodes"], "--graph-family", "random", "--arch", task["arch"],
                "--loss", task["loss"], "--context-len", 500, "--seed", task["seed"],
                "--edge-prob-min", .7, "--edge-prob-max", 1., "--output-dir", dest.parent,
                "--eval-checkpoint", task["checkpoint"], "--test-size", count,
                "--num-eval-dags", 2 if smoke else 20, "--eval-context-lens", *contexts,
                "--eval-batch-size", 13 if smoke else 512, "--summary-only", "--include-kl", "--union-fully-connected"]
        assert run == f"rdag_seed{task['seed']}_{model['suffix']}"
        command("train_random_dag.py", args)
    else:
        command("eval_fixed_structures.py", ["--checkpoint", task["checkpoint"], "--output-dir", dest / "fixed_structures",
                "--num-nodes", model["nodes"], "--graph-family", model["family"], "--test-size", count,
                "--context-lens", *contexts, "--batch-size", 13 if smoke else 512,
                "--union-parents", "--summary-only", "--include-kl"])


def run_task(mode, index):
    tasks = [t for t in get_manifest()["tasks"] if t["mode"] == mode]
    task = tasks[index]
    dest = Path(task["destination"])
    marker = dest / "complete.json"
    if marker.exists():
        validate_task(task)
        print(f"Already complete: {dest}")
        return
    if mode == "convert":
        base, files = source_files(task["model"], task["seed"])
        for source in files:
            target = dest / source.relative_to(base)
            target.parent.mkdir(parents=True, exist_ok=True)
            aggregate_raw(source, task["model"]["random"]).to_csv(target, index=False)
    else:
        inference(task)
    discrepancy = validate_task(task)
    marker.write_text(json.dumps(dict(task=task["index"], mode=mode, commit=os.environ["GIT_COMMIT"],
                                     max_tv_difference=discrepancy), indent=2) + "\n")
    print(f"PASS {mode} task {index}: {dest}; max TV difference={discrepancy}", flush=True)


def smoke():
    tasks = get_manifest()["tasks"]
    for random, arch in itertools.product((False, True), ("gpt2", "theory")):
        original = next(t for t in tasks if t["mode"] == "infer" and t["model"]["random"] == random and t["arch"] == arch)
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"], prefix="kl-smoke-") as temp:
            task = dict(original, destination=str(Path(temp) / Path(original["destination"]).name))
            inference(task, smoke=True)
            for path in Path(task["destination"]).rglob("eval_tv_*.csv"):
                df = pd.read_csv(path)
                assert len(df) == 3 * task["model"]["nodes"] and (df.num_episodes == 13).all()
                assert np.isfinite(df[[f"kl_{m}" for m in METHODS]]).all().all()
            model = task["model"]
            graph = "chain" if random else "lag1"
            command("plot_eval_random_dag.py", ["--output-dir", temp, "--figure-dir", ROOT / "smoke",
                    "--run-prefix", model["prefix"], "--run-suffix", model["suffix"],
                    "--num-nodes", model["nodes"], "--seeds", task["seed"], "--show-union",
                    "--metric", "kl", "--eval-type", "fixed", "--structure", graph,
                    "--title", f"SMOKE ONLY: {model['suite']} {arch}, KL"])
    print("PASS: four real-checkpoint GPU smoke evaluations and four-panel KL plotting", flush=True)


def report():
    manifest = get_manifest()
    # Presentation uses CE-trained models only; retained TV evaluations are archival.
    manifest["models"] = [m for m in manifest["models"] if m["label"].endswith(", CE")]
    manifest["tasks"] = [t for t in manifest["tasks"] if t["model"]["label"].endswith(", CE")]
    figure_root = ROOT / "ce_figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    records = []
    for task in manifest["tasks"]:
        assert (Path(task["destination"]) / "complete.json").exists(), task["destination"]
        validate_task(task, compare_tv=False)
        for path in sorted(Path(task["destination"]).rglob("eval_tv_*.csv")):
            df = pd.read_csv(path)
            for _, row in df.iterrows():
                records.append(dict(suite=task["model"]["suite"], model=task["model"]["label"], seed=task["seed"],
                                    graph=path.stem.removeprefix("eval_tv_"), **row.to_dict()))
    pd.DataFrame(records).to_csv(figure_root / "results_per_seed_node.csv", index=False)
    figures = 0
    for model in manifest["models"]:
        from data import get_graph_family
        graphs = get_graph_family(model["family"], model["nodes"], seed=42)[1]
        common = ["--output-dir", model["destination"], "--figure-dir", figure_root / model["suite"] / model["id"], "--run-prefix", model["prefix"],
                  "--run-suffix", model["suffix"], "--num-nodes", model["nodes"], "--seeds", *SEEDS,
                  "--show-union", "--metric", "kl", "--model-marker", "D" if "CE" in model["label"] else "o"]
        if model["random"]:
            common += ["--union-fully-connected"]
        for graph in [*graphs, *(["random_dags"] if model["random"] else [])]:
            display_label = model["label"].replace("GPT-2 12L/8H", "Original construction")
            args = common + ["--title", f"{model['suite']}: {display_label}\n{graph}; validation-TV-selected checkpoint"]
            args += ["--eval-type", "random_dags"] if graph == "random_dags" else ["--eval-type", "fixed", "--structure", graph]
            command("plot_eval_random_dag.py", args, timeout=600)
            figures += 1
    for suite in sorted({m["suite"] for m in manifest["models"]}):
        group = [m for m in manifest["models"] if m["suite"] == suite]
        model = group[0]
        args = ["--run-prefix", model["prefix"], "--run-suffix", model["suffix"], "--num-nodes", model["nodes"],
                "--graph-family", model["family"], "--seeds", *SEEDS, "--show-union", "--metric", "kl",
                "--output-dir", figure_root / suite, "--tag", "_hpo_ce", "--zoom-min", 50,
                "--title", f"{suite}: CE-trained models, KL evaluation"]
        if model["random"]:
            args += ["--union-fully-connected"]
        for m in group:
            args += ["--run", m["label"].replace("GPT-2 12L/8H", "Original construction"), m["destination"]]
        command("plot_random_dag_compare.py", args, timeout=600)
    (figure_root / "report_complete.json").write_text(json.dumps(dict(four_panel_figures=figures, suites=5,
             comparison_figures=10, seed_tasks=len(manifest["tasks"]), git_commit=os.environ["GIT_COMMIT"]), indent=2) + "\n")
    print(f"PASS: {figures} four-panel figures and 10 zoom/per-node comparison figures", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "smoke", "convert", "infer", "report"])
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    print(f"Git commit: {os.environ.get('GIT_COMMIT')}; mode={args.mode}; index={args.index}", flush=True)
    if args.mode in ("convert", "infer"):
        run_task(args.mode, args.index)
    else:
        globals()[args.mode]()
