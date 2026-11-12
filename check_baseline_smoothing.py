"""Paired counting-smoothing diagnostic on frozen mixed/lag-family evaluations."""
import json
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import get_graph_family, compile_template_from_structure, init_graph_params_uniform, structure_title
from data.multigraph_sampler import sample_many_graphs
from utils.evaluate import _cell_counts, _compute_parent_cfg
from utils.kl_metrics import kl_divergence_safe
from rebuttal_kl import ROOT, CONTEXTS, SEEDS, get_manifest

OUT = ROOT / "smoothing_diagnostic"
METHODS = ("naive", "bayes", "union_bayes")


def saved(model, seed, graph):
    return pd.read_csv(Path(model["destination"]) /
        f"{model['prefix']}_seed{seed}_{model['suffix']}_eval/fixed_structures/eval_tv_{graph}.csv")


def replay(family, nodes=7, random_seed=None):
    graphs, names = get_graph_family(family, nodes, seed=42 if random_seed is None else random_seed+5000)
    templates = [compile_template_from_structure(g) for g in graphs]
    union = [np.unique(np.concatenate([tpl.parent_idx[t] for tpl in templates])) for t in range(nodes)]
    if random_seed is not None:
        union = [np.arange(t) for t in range(nodes)]
    param_rng = np.random.default_rng(9999 if random_seed is None else random_seed+2000)
    records, tails = [], []
    for i, (tpl, name) in enumerate(zip(templates, names)):
        params = init_graph_params_uniform(tpl, num_graphs=5000,
                                          seed=int(param_rng.integers(0, 1_000_000)))
        rng = np.random.default_rng(123 + i * 1000 if random_seed is None else 123)
        for context in CONTEXTS:
            sums = {}
            for start in range(0, 5000, 512):
                b = min(512, 5000-start)
                ids = rng.integers(0, 5000, size=b, dtype=np.int64)
                x = sample_many_graphs(template=tpl, p1_list=params, graph_ids=ids,
                                       num_examples=context+1, rng=rng)
                if context < 300:
                    continue  # Still consume all earlier draws to preserve exact episodes.
                for t in range(nodes):
                    cfg = _compute_parent_cfg(x[:, -1, :], tpl.parent_idx[t])
                    p = params[t][ids, cfg].astype(np.float64)
                    for method, parents in zip(METHODS, (np.arange(t), tpl.parent_idx[t], union[t])):
                        n1, n = _cell_counts(x[:, :-1, :], parents, t)
                        cfg = _compute_parent_cfg(x[:, -1, :], parents)
                        one, total = n1[np.arange(b), cfg], n[np.arange(b), cfg]
                        for alpha in (0., .5, 1.):
                            q = np.divide(one+alpha, total+2*alpha,
                                          out=np.full(b, np.nan), where=(total+2*alpha)>0)
                            tv = np.where(np.isfinite(q), np.abs(q-p), 1.)
                            kl = kl_divergence_safe(p, q)
                            for metric, vals in (("tv", tv), ("kl", kl)):
                                key = (t, method, alpha, metric)
                                sums[key] = sums.get(key, 0.) + vals.sum()
                            if alpha == 0:
                                clip = np.isfinite(q) & ((q < 1e-6) | (q > 1-1e-6))
                                empty = ~np.isfinite(q)
                                for category, mask in (("boundary", clip), ("empty", empty),
                                                       ("interior", ~(clip | empty))):
                                    tails.append(dict(graph=name, context_len=context, target_index=t,
                                        method=method, category=category, count=int(mask.sum()),
                                        kl_sum=float(kl[mask].sum())))
            for (t, method, alpha, metric), value in sums.items():
                records.append(dict(graph=name, context_len=context, target_index=t,
                                    method=method, alpha=alpha, metric=metric, value=value/5000))
    return pd.DataFrame(records), pd.DataFrame(tails), names


def plot(suite, models, stats, names, alpha, metric):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, graph in zip(axes, names):
        for model, color, label in zip(models, ("C7", "C0"),
                                      ("Original construction", "Theory construction (2L/1H)")):
            frames = [saved(model, seed, graph).query("context_len >= 300")
                      .groupby("context_len")[f"{metric}_model"].mean() for seed in SEEDS]
            values = pd.concat(frames, axis=1)
            ax.errorbar(values.index, values.mean(axis=1), yerr=values.std(axis=1),
                        color=color, marker="D", capsize=3, label=label)
        for method, label, color in zip(METHODS, ("Naive", "Bayes (true parents)", "Bayes (union parents)"),
                                       ("C1", "C2", "C3")):
            if suite.startswith("random") and method == "union_bayes":
                continue
            subset = stats[(stats.graph==graph) & (stats.alpha==alpha) &
                           (stats.metric==metric) & (stats.method==method)]
            if "seed" in subset:
                d = subset.groupby(["context_len", "seed"]).value.mean().unstack("seed")
                if method == "union_bayes":
                    label = "Bayes (union parents = Naive)"
                ax.errorbar(d.index, d.mean(axis=1), yerr=d.std(axis=1), color=color,
                            marker="s" if method=="union_bayes" else "o",
                            linestyle="--" if method=="union_bayes" else "-",
                            markerfacecolor="none" if method=="union_bayes" else color,
                            capsize=3, label=label)
            else:
                d = subset.groupby("context_len").value.mean()
                ax.plot(d.index, d, color=color, marker="o", label=label)
        ax.set_title(structure_title(graph))
        ax.set_xlabel("Number of Examples")
        ax.set_xticks([300, 400, 500])
        ax.grid(alpha=.3)
    axes[0].set_ylabel("KL divergence (nats)" if metric=="kl" else "TV distance")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .045), ncol=3, fontsize=10)
    rule = {0.: "Unsmoothed MLE", .5: "Jeffreys smoothing (alpha = beta = 0.5)",
            1.: "Laplace smoothing (alpha = beta = 1)"}[alpha]
    fig.suptitle(f"{suite}: {rule}; 300–500 examples")
    fig.tight_layout(rect=(0, .22, 1, .94))
    fig.text(.5, .005, "Frozen model predictions; all counting baselines use the same smoothing. KL clipping: 1e-6.",
             ha="center", fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / suite / f"{metric}_alpha{alpha:g}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--random-only", action="store_true")
    args = parser.parse_args()
    # Analytic checks: empty cells, all-zero cells, and well-populated cells.
    np.testing.assert_allclose((np.array([0., 0., 50.])+.5)/(np.array([0., 3., 100.])+1), [.5,.125,.5])
    manifest = get_manifest()
    audit = json.loads((OUT / "complete.json").read_text())["audit"] if (OUT / "complete.json").exists() else {}
    suites = [("mixed7", "paper", 7), ("disjoint7", "disjoint", 7), ("nested7", "nested", 7),
              ("random7", "paper", 7), ("random10", "paper", 10)]
    for suite, family, nodes in suites:
        if args.random_only and not suite.startswith("random"):
            continue
        models = sorted([m for m in manifest["models"] if m["suite"]==suite and
                         m["label"].endswith(", CE") and "4L" not in m["label"]],
                        key=lambda m: "Theory" in m["label"])
        if args.plot_only:
            assert (OUT / "complete.json").exists(), "Complete replay validation first"
            stats = pd.read_csv(OUT / suite / "baseline_metrics.csv")
            names = get_graph_family(family, nodes, seed=42)[1]
            for alpha in (0., .5, 1.):
                for metric in ("tv", "kl"):
                    plot(suite, models, stats, names, alpha, metric)
            print(f"Replotted {suite}", flush=True)
            continue
        if suite.startswith("random"):
            frames, tail_frames = [], []
            for seed in SEEDS:
                frame, tail_frame, names = replay(family, nodes, seed)
                frames.append(frame.assign(seed=seed))
                tail_frames.append(tail_frame.assign(seed=seed))
            stats, tails = pd.concat(frames), pd.concat(tail_frames)
        else:
            stats, tails, names = replay(family)
        maximum = 0.
        for model in models:
            for seed in SEEDS:
                for graph in names:
                    old = saved(model, seed, graph).query("context_len >= 300").set_index(["context_len", "target_index"])
                    for method in METHODS:
                        for metric in ("tv", "kl"):
                            subset = stats[(stats.graph==graph) & (stats.alpha==0) &
                                (stats.method==method) & (stats.metric==metric)]
                            if "seed" in subset:
                                subset = subset[subset.seed==seed]
                            new = subset.set_index(["context_len", "target_index"]).value
                            expected = old.loc[new.index, f"{metric}_{method}"]
                            np.testing.assert_allclose(new, expected, rtol=0, atol=1e-10,
                                                       err_msg=f"{suite} {graph} {seed} {method} {metric}")
                            maximum = max(maximum, float(np.max(np.abs(new-expected))))
        dest = OUT / suite
        dest.mkdir(parents=True, exist_ok=True)
        stats.to_csv(dest / "baseline_metrics.csv", index=False)
        tail_keys = ["graph", "context_len", "target_index", "method", "category"] + (["seed"] if "seed" in tails else [])
        tails.groupby(tail_keys)[["count", "kl_sum"]].sum().to_csv(dest / "kl_contributions.csv")
        for alpha in (0., .5, 1.):
            for metric in ("tv", "kl"):
                plot(suite, models, stats, names, alpha, metric)
        audit[suite] = dict(max_baseline_replay_difference=maximum, models=[m["label"] for m in models],
                            commit=os.environ["GIT_COMMIT"])
        (OUT / "complete.json").write_text(json.dumps(dict(commit=os.environ["GIT_COMMIT"], audit=audit), indent=2)+"\n")
        print(f"PASS {suite}: replay difference {maximum}; six comparisons saved", flush=True)
    if not args.plot_only:
        (OUT / "complete.json").write_text(json.dumps(dict(commit=os.environ["GIT_COMMIT"], audit=audit), indent=2)+"\n")


if __name__ == "__main__":
    main()
