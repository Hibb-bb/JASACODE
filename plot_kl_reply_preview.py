#!/usr/bin/env python3
"""Render complete three-seed configurations now, and a final two-row random-DAG page."""
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from rebuttal_kl import ROOT, SEEDS, command, get_manifest
from data import get_graph_family, structure_title

OUT = ROOT / "reply_figures_ce"


def label(model):
    old = model["label"]
    if old == "GPT-2 original TV":
        return "Original settings (TV)"
    return old.replace("GPT-2 12L/8H", "Original construction").replace("Theory 2L/1H", "Theory construction (2L/1H)").replace("Theory 4L/1H", "Theory construction (4L/1H)")


def complete(model):
    return all((Path(model["destination"]) / f"{model['prefix']}_seed{s}_{model['suffix']}_eval/complete.json").exists() for s in SEEDS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = get_manifest()
    manifest["models"] = [m for m in manifest["models"] if m["label"].endswith(", CE")]
    ready = [m for m in manifest["models"] if complete(m)]
    status = {}
    for suite in sorted({m["suite"] for m in manifest["models"]}):
        group = [m for m in ready if m["suite"] == suite]
        expected = [m for m in manifest["models"] if m["suite"] == suite]
        status[suite] = {"ready": [label(m) for m in group], "pending": [label(m) for m in expected if m not in group]}
        if not group:
            continue
        model = group[0]
        note = " (partial model set)" if len(group) != len(expected) else ""
        args = ["--run-prefix", model["prefix"], "--run-suffix", model["suffix"], "--num-nodes", model["nodes"],
                "--graph-family", model["family"], "--seeds", *SEEDS, "--show-union", "--metric", "kl",
                "--output-dir", OUT / suite, "--tag", "_reply", "--zoom-min", 50,
                "--title", f"{suite}: CE-trained models, three-seed KL comparison{note}"]
        if model["random"]:
            args += ["--union-fully-connected"]
        for m in group:
            args += ["--run", label(m), m["destination"]]
        command("plot_random_dag_compare.py", args, timeout=600)
        # Full original-paper layout for the requested 2L/1H CE construction.
        for m in group:
            if m["label"] != "Theory 2L/1H, CE":
                continue
            for graph in get_graph_family(m["family"], m["nodes"], seed=42)[1]:
                args = ["--output-dir", m["destination"], "--figure-dir", OUT / suite / "theory_ce_four_panel",
                        "--run-prefix", m["prefix"], "--run-suffix", m["suffix"], "--num-nodes", m["nodes"],
                        "--seeds", *SEEDS, "--show-union", "--metric", "kl", "--model-marker", "D",
                        "--eval-type", "fixed", "--structure", graph,
                        "--title", f"{suite}: theory construction (2L/1H), CE\n{structure_title(graph)}"]
                if m["random"]:
                    args += ["--union-fully-connected"]
                command("plot_eval_random_dag.py", args, timeout=600)
    (OUT / "availability.json").write_text(json.dumps(status, indent=2) + "\n")
    # One page: two node counts x three fixed test graphs. Require every model/seed.
    if not status["random7"]["pending"] and not status["random10"]["pending"]:
        for zoom in (False, True):
            fig, axes = plt.subplots(2, 3, figsize=(14, 8))
            for row, suite in enumerate(("random7", "random10")):
                group = [m for m in ready if m["suite"] == suite]
                for col, graph in enumerate(("tree", "chain", "general")):
                    ax = axes[row, col]
                    for i, m in enumerate(group):
                        seed_frames = []
                        for seed in SEEDS:
                            path = Path(m["destination"]) / f"rdag_seed{seed}_{m['suffix']}_eval/fixed_structures/eval_tv_{graph}.csv"
                            df = pd.read_csv(path).groupby("context_len")[["kl_model", "kl_naive", "kl_bayes"]].mean()
                            df["seed"] = seed
                            seed_frames.append(df.reset_index())
                        agg = pd.concat(seed_frames).groupby("context_len").agg(["mean", "std"])
                        if zoom:
                            agg = agg.loc[agg.index >= 50]
                        ax.errorbar(agg.index, agg.kl_model["mean"], yerr=agg.kl_model["std"],
                                    marker="D" if "CE" in m["label"] else "o", markersize=3,
                                    color=["C7", "C0", "C4", "C6", "C5"][i], capsize=2, label=label(m))
                        if i == 0:
                            for key, name, color in (("kl_naive", "Naive = union parents", "C1"), ("kl_bayes", "Bayes (true parents)", "C2")):
                                ax.errorbar(agg.index, agg[key]["mean"], yerr=agg[key]["std"], color=color, capsize=2, label=name)
                    ax.set_title(f"{m['nodes']} nodes: {graph.title()}")
                    ax.set_xlabel("Number of Examples")
                    ax.grid(alpha=.3)
                    if col == 0:
                        ax.set_ylabel("KL divergence (nats)")
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9)
            fig.suptitle("Random-DAG training: original and theory constructions; CE-trained models")
            fig.tight_layout(rect=(0, .15, 1, .95))
            tag = "zoom" if zoom else "full"
            for extension in ("png", "pdf"):
                fig.savefig(OUT / f"random7_10_one_page_{tag}.{extension}", dpi=220, bbox_inches="tight")
            plt.close(fig)
    print("Completed available figures:", json.dumps(status), flush=True)


if __name__ == "__main__":
    print("Git commit:", os.environ.get("GIT_COMMIT"), flush=True)
    main()
