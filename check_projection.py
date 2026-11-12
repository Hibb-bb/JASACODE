"""Fixed-grid binary Section-5 projection sensitivity; raw predictions, never mean-KL clipping."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rebuttal_kl import ROOT, CONTEXTS, SEEDS, get_manifest
from utils.kl_metrics import kl_divergence_safe

OUT = ROOT / "projection_diagnostic"
FLOORS = (1e-6, .001, .005, .01, .02, .05)
SUITES = ("mixed7", "disjoint7", "nested7", "random7", "random10")
METHODS = ("model", "naive", "bayes", "union_bayes")


def tasks():
    return [t for t in get_manifest()["tasks"] if t["model"]["label"].endswith(", CE")
            and "4L" not in t["model"]["label"]]


def aggregate(frame, graph):
    rows = []
    for (context, node), group in frame.groupby(["context_len", "target_index"]):
        p = group.p_true.to_numpy()
        for method in METHODS:
            q = group[f"p_hat_{method}"].to_numpy()
            for floor in FLOORS:
                kl = kl_divergence_safe(p, q, eps=floor)
                projected = np.clip(np.where(np.isfinite(q), q, .5), floor, 1-floor)
                rows.append(dict(graph=graph, context_len=context, target_index=node,
                    method=method, floor=floor, kl=float(kl.mean()),
                    tv=float(np.abs(p-projected).mean()), count=len(p),
                    projected_fraction=float((np.isfinite(q) & ((q<floor)|(q>1-floor))).mean())))
    return pd.DataFrame(rows)


def regenerate(task):
    import torch
    from data import get_graph_family, compile_template_from_structure, init_graph_params_uniform
    from data.multigraph_sampler import sample_many_graphs
    from utils.evaluate import _build_icl_x, _compute_parent_cfg, _mle_given_parent_set
    from utils.trainer import ICLLightningModule
    assert torch.cuda.is_available(), "Compact predictions require a GPU replay"
    m, seed = task["model"], task["seed"]
    lit = ICLLightningModule.load_from_checkpoint(task["checkpoint"], map_location="cuda")
    model = lit.model.to("cuda").eval()
    graphs, names = get_graph_family(m["family"], m["nodes"], seed=seed+5000 if m["random"] else 42)
    templates = [compile_template_from_structure(g) for g in graphs]
    union = [np.arange(t) if m["random"] else np.unique(np.concatenate([g.parent_idx[t] for g in templates]))
             for t in range(m["nodes"])]
    prng = np.random.default_rng(seed+2000 if m["random"] else 9999)
    for i, (tpl, name) in enumerate(zip(templates, names)):
        params = init_graph_params_uniform(tpl, num_graphs=5000, seed=int(prng.integers(0, 1_000_000)))
        rng = np.random.default_rng(123 if m["random"] else 123+i*1000)
        frames = []
        for context in CONTEXTS:
            for start in range(0, 5000, 512):
                b = min(512, 5000-start)
                ids = rng.integers(0, 5000, size=b, dtype=np.int64)
                x = sample_many_graphs(template=tpl, p1_list=params, graph_ids=ids,
                                      num_examples=context+1, rng=rng)
                if context < 300:
                    continue
                for t in range(m["nodes"]):
                    p = params[t][ids, _compute_parent_cfg(x[:, -1, :], tpl.parent_idx[t])]
                    inp = _build_icl_x(x, t, int(lit.hparams.get("mask_value", 0)))
                    with torch.inference_mode():
                        q = torch.sigmoid(model(torch.as_tensor(inp, dtype=torch.float32, device="cuda"))).cpu().numpy().reshape(-1)
                    frame = dict(context_len=np.full(b, context), target_index=np.full(b, t), p_true=p, p_hat_model=q)
                    for method, parents in zip(METHODS[1:], (np.arange(t), tpl.parent_idx[t], union[t])):
                        frame[f"p_hat_{method}"] = _mle_given_parent_set(x, parents, t)[0]
                    frames.append(pd.DataFrame(frame))
        yield name, pd.concat(frames, ignore_index=True)


def run(index):
    np.testing.assert_allclose(kl_divergence_safe(np.array([0., .5, 1.]), np.array([0., .5, 1.]), eps=.01),
                               [-np.log(.99), 0., -np.log(.99)], atol=1e-14)
    task = tasks()[index]
    m = task["model"]
    files = sorted((Path(task["source"]) / "fixed_structures").glob("eval_tv_*.csv"))
    assert len(files)==3
    raw = "p_hat_model" in pd.read_csv(files[0], nrows=0).columns
    cache = OUT / "raw_predictions" / str(index)
    cache_ready = all((cache / (p.stem + ".csv.gz")).exists() for p in files)
    def read_raw():
        for path in files:
            cols = ["context_len", "target_index", "p_true"] + [f"p_hat_{x}" for x in METHODS]
            header = pd.read_csv(path, nrows=0).columns
            frames = [chunk[chunk.context_len>=300] for chunk in pd.read_csv(path, usecols=[c for c in cols if c in header], chunksize=100000)]
            df = pd.concat(frames, ignore_index=True)
            if m["random"]:
                df["p_hat_union_bayes"] = df.p_hat_naive
            yield path.stem.removeprefix("eval_tv_"), df
    results, discrepancies = [], []
    def cached():
        for path in files:
            yield path.stem.removeprefix("eval_tv_"), pd.read_csv(cache / (path.stem + ".csv.gz"))
    for graph, frame in cached() if cache_ready else (read_raw() if raw else regenerate(task)):
        result = aggregate(frame, graph)
        if m["random"]:
            np.testing.assert_allclose(result[result.method=="naive"].kl.to_numpy(),
                                       result[result.method=="union_bayes"].kl.to_numpy(), atol=1e-14)
        old = pd.read_csv(Path(task["destination"]) / f"fixed_structures/eval_tv_{graph}.csv").set_index(["context_len", "target_index"])
        for method in METHODS:
            d = result[(result.floor==1e-6) & (result.method==method)].set_index(["context_len", "target_index"])
            expected = old.loc[d.index, f"kl_{method}"]
            np.testing.assert_allclose(d.kl, expected, rtol=0, atol=2e-5 if method=="model" else 1e-10)
            assert (d["count"]==5000).all()
            discrepancies.append(float(np.max(np.abs(d.kl-expected))))
        results.append(result)
        if not raw and not cache_ready:
            cache.mkdir(parents=True, exist_ok=True)
            target = cache / f"eval_tv_{graph}.csv.gz"
            partial = target.with_suffix(".gz.partial")
            frame.to_csv(partial, index=False, compression={"method":"gzip", "compresslevel":3})
            partial.replace(target)
    dest = OUT / "tasks"
    dest.mkdir(parents=True, exist_ok=True)
    pd.concat(results).to_csv(dest / f"{index}.csv", index=False)
    (dest / f"{index}.json").write_text(json.dumps(dict(suite=m["suite"], model=m["label"], seed=task["seed"],
        source="prediction cache" if cache_ready else ("saved raw" if raw else "checkpoint replay"), max_kl_difference=max(discrepancies),
        commit=os.environ["GIT_COMMIT"]), indent=2)+"\n")
    print(f"PASS {index}: {m['suite']} {m['label']} seed {task['seed']}", flush=True)


def report():
    from data import structure_title
    frames = []
    pending = []
    for i, t in enumerate(tasks()):
        if not (OUT / "tasks" / f"{i}.json").exists():
            pending.append(i)
            continue
        frames.append(pd.read_csv(OUT / "tasks" / f"{i}.csv").assign(suite=t["model"]["suite"],
            model=t["model"]["label"], seed=t["seed"]))
    all_data = pd.concat(frames, ignore_index=True)
    all_data.to_csv(OUT / "results.csv", index=False)
    comparisons = []
    for suite in SUITES:
        if any(tasks()[i]["model"]["suite"]==suite for i in pending):
            continue
        data = all_data[all_data.suite==suite]
        models = sorted(data.model.unique(), key=lambda s: "Theory" in s)
        from data import get_graph_family
        representative = next(t["model"] for t in tasks() if t["model"]["suite"]==suite)
        graphs = get_graph_family(representative["family"],representative["nodes"],seed=42)[1]
        dest = OUT / suite
        dest.mkdir(exist_ok=True)
        for mode in ("baselines_only", "all_methods"):
            for floor in FLOORS:
                fig, axes = plt.subplots(1, 3, figsize=(16, 5))
                for ax, graph in zip(axes, graphs):
                    subset = data[data.graph==graph]
                    for model, color, label in zip(models, ("C7", "C0"), ("Original construction", "Theory construction (2L/1H)")):
                        d = subset[(subset.model==model)&(subset.method=="model")&(subset.floor==(floor if mode=="all_methods" else 1e-6))]
                        d = d.groupby(["context_len", "seed"]).kl.mean().unstack("seed")
                        ax.errorbar(d.index, d.mean(axis=1), yerr=d.std(axis=1), color=color, marker="D", capsize=3, label=label)
                    for method, color, label in zip(METHODS[1:], ("C1", "C2", "C3"), ("Naive", "Bayes (true parents)", "Bayes (union parents)")):
                        if representative["random"] and method == "union_bayes":
                            continue
                        d = subset[(subset.model==models[0])&(subset.method==method)&(subset.floor==floor)]
                        d = d.groupby(["context_len", "seed"]).kl.mean().unstack("seed")
                        ax.errorbar(d.index, d.mean(axis=1), yerr=d.std(axis=1), color=color, marker="o", capsize=3,
                                    linestyle="--" if method=="union_bayes" else "-", label=label)
                    for model in models:
                        vals = {}
                        for method in METHODS:
                            f = (1e-6 if mode=="baselines_only" and method=="model" else floor)
                            vals[method] = subset[(subset.model==model)&(subset.method==method)&(subset.floor==f)&(subset.context_len==500)].kl.mean()
                        comparisons.append(dict(suite=suite, graph=graph, model_label=model, mode=mode, floor=floor,
                                                **vals, model_minus_union=vals["model"]-vals["union_bayes"],
                                                model_minus_bayes=vals["model"]-vals["bayes"]))
                    ax.set_title(structure_title(graph)); ax.set_xlabel("Number of Examples")
                    ax.set_xticks([300,400,500]); ax.grid(alpha=.3)
                axes[0].set_ylabel("KL divergence (nats)")
                fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.035), ncol=3)
                fig.suptitle(f"{suite}: probability floor {floor:g} (gamma={2*floor:g}); " +
                             ("counting baselines only" if mode=="baselines_only" else "all methods"))
                fig.tight_layout(rect=(0,.20,1,.94))
                fig.text(.5,.005,"No pseudo-counts. Same test samples. Undefined counting predictions: uniform.",ha="center",fontsize=8)
                for ext in ("png","pdf"):
                    fig.savefig(dest/f"{mode}_eps{floor:g}.{ext}",dpi=180,bbox_inches="tight")
                plt.close(fig)
    pd.DataFrame(comparisons).to_csv(OUT / "comparison_at_500.csv", index=False)
    (OUT/("pending.json" if pending else "complete.json")).write_text(json.dumps(dict(commit=os.environ["GIT_COMMIT"], floors=FLOORS,
        suites=SUITES, task_count=len(tasks()), pending=pending),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("mode",choices=["run","report","inventory"]); p.add_argument("--index",type=int,default=0)
    a=p.parse_args()
    if a.mode=="inventory":
        for i,t in enumerate(tasks()):
            files=list((Path(t["source"])/"fixed_structures").glob("eval_tv_*.csv"))
            print(i, "CPU" if "p_hat_model" in pd.read_csv(files[0],nrows=0).columns else "GPU",t["model"]["suite"],t["model"]["label"],t["seed"])
    elif a.mode=="run": run(a.index)
    else: report()
