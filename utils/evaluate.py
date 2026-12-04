from __future__ import annotations

import csv
import gzip
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Optional

import numpy as np
import torch

from data.bn_template import BNTemplate, CPT_UPPER
from data.multigraph_sampler import sample_many_graphs
from data.binary_bn import BNError
from .kl_metrics import binary_kl_metrics

# Midpoint grid on (0, CPT_UPPER) for posterior integrals under the Uniform(0, CPT_UPPER) CPT prior.
_P_GRID = (np.arange(1000) + 0.5) * (CPT_UPPER / 1000)
_LOG_P = np.log(_P_GRID)
_LOG_1MP = np.log1p(-_P_GRID)


@dataclass
class EvalSpec:
    context_lens: Sequence[int]
    num_episodes: int = 2000
    seed: int = 0
    output_csv: str = "eval_tv.csv"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    infer_batch_size: int = 512
    mask_value: int = 0  # fill value for hidden entries in the model input; must match training
    summary_only: bool = False  # save mean TV per context/node instead of per-episode predictions
    include_kl: bool = False
    baseline_kl_eps: float = 1e-6
    forward_batch_size: Optional[int] = None  # split inference without changing simulation draws


def _compute_parent_cfg(
    test_prefix: np.ndarray,
    parent_idx: np.ndarray,
) -> np.ndarray:
    """parent_config id = sum parent_value[j] * 2^j. Returns (B,) int64."""
    k = int(parent_idx.size)
    if k == 0:
        return np.zeros((test_prefix.shape[0],), dtype=np.int64)
    pv = test_prefix[:, parent_idx].astype(np.int64)
    weights = (1 << np.arange(k, dtype=np.int64))[None, :]
    return (pv * weights).sum(axis=1)


def _compute_prefix_cfg_binary(rows: np.ndarray) -> np.ndarray:
    """Config id for prefix (x_0..x_{t-1}); rows (B, nprev), binary digits."""
    nprev = int(rows.shape[1])
    weights = (1 << np.arange(nprev, dtype=np.int64))[None, :]
    return (rows.astype(np.int64) * weights).sum(axis=1)


def _icl_masked_x(X_full: np.ndarray, target_index: int, mask_value: int = 0) -> np.ndarray:
    """Same node masking as the model ICL input (without appended target_index channel).

    Context rows: fill columns t+1..N-1 with mask_value. Test row: fill columns t..N-1.
    """
    B, L, N = X_full.shape
    t = int(target_index)
    X_mask = X_full.astype(np.int64, copy=True)
    if t + 1 < N:
        X_mask[:, : L - 1, t + 1 :] = mask_value
    X_mask[:, L - 1, t:] = mask_value
    return X_mask


def _build_icl_x(
    X_full: np.ndarray,
    target_index: int,
    mask_value: int = 0,
) -> np.ndarray:
    """Build model input (B, L, N+1) with masking and appended target_index."""
    B, L, N = X_full.shape
    t = int(target_index)
    X_mask = _icl_masked_x(X_full, target_index, mask_value)
    tgt_feat = np.full((B, L, 1), t, dtype=np.int64)
    X_out = np.concatenate([X_mask, tgt_feat], axis=2)
    return X_out


def _tv_abs_binary_safe(p_hat: np.ndarray, p_true: np.ndarray) -> np.ndarray:
    """|p_hat - p_true|; non-finite -> 1.0."""
    tv = np.abs(p_hat - p_true)
    return np.where(np.isfinite(tv), tv, 1.0)


def _naive_graph_agnostic_from_context(
    X_full: np.ndarray,
    target_index: int,
) -> np.ndarray:
    """
    Paper-correct naive: MLE P(X_t=1 | x_0..x_{t-1}) from masked context.
    Conditions on ALL preceding variables (= fully-connected MLE, ignores true DAG).
    t==0 -> marginal over context. Zero matching context rows -> nan.
    """
    B, L, N = X_full.shape
    m = L - 1
    t = int(target_index)
    X_mask = _icl_masked_x(X_full, target_index)
    X_ctx = X_mask[:, :m, :]
    y_ctx = X_ctx[:, :, t].astype(np.int64)
    nprev = t
    Kconfigs = 1 << nprev

    if nprev == 0:
        cfg_ctx = np.zeros((B, m), dtype=np.int64)
        cfg_test = np.zeros((B,), dtype=np.int64)
    else:
        flat = X_ctx[:, :, :nprev].reshape(B * m, nprev)
        cfg_ctx = _compute_prefix_cfg_binary(flat).reshape(B, m)
        cfg_test = _compute_prefix_cfg_binary(X_mask[:, L - 1, :nprev])

    p_hat = np.empty((B,), dtype=np.float64)
    for i in range(B):
        tot = np.bincount(cfg_ctx[i], minlength=Kconfigs).astype(np.float64)
        one = np.bincount(cfg_ctx[i], weights=y_ctx[i].astype(np.float64), minlength=Kconfigs)
        c = int(cfg_test[i])
        den = tot[c]
        p_hat[i] = one[c] / den if den > 0 else np.nan
    return p_hat


def _naive_context_tot_at_prefix(
    X_full: np.ndarray,
    target_index: int,
) -> np.ndarray:
    """Count context rows whose masked prefix matches test prefix. (B,) int64."""
    B, L, N = X_full.shape
    m = L - 1
    t = int(target_index)
    nprev = t
    Kconfigs = 1 << nprev
    X_mask = _icl_masked_x(X_full, target_index)
    X_ctx = X_mask[:, :m, :]

    if nprev == 0:
        cfg_ctx = np.zeros((B, m), dtype=np.int64)
        cfg_test = np.zeros((B,), dtype=np.int64)
    else:
        flat = X_ctx[:, :, :nprev].reshape(B * m, nprev)
        cfg_ctx = _compute_prefix_cfg_binary(flat).reshape(B, m)
        cfg_test = _compute_prefix_cfg_binary(X_mask[:, L - 1, :nprev])

    out = np.empty((B,), dtype=np.int64)
    for i in range(B):
        tot = np.bincount(cfg_ctx[i], minlength=Kconfigs).astype(np.int64)
        out[i] = tot[int(cfg_test[i])]
    return out


def _mle_given_parent_set(
    X_full: np.ndarray,
    parents_idx: np.ndarray,
    target_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    MLE P(X_t=1 | cfg of parents_idx) from masked context, for any parent set.
    Returns (p_hat, tot), both (B,): tot counts context rows matching the test cfg,
    and p_hat is nan where tot == 0.
    """
    B, L, N = X_full.shape
    m = L - 1
    t = int(target_index)
    parents_idx = np.asarray(parents_idx, dtype=np.int64)
    k = int(parents_idx.size)
    K = 1 << k

    X_mask = _icl_masked_x(X_full, target_index)
    X_ctx = X_mask[:, :m, :]
    y_ctx = X_ctx[:, :, t].astype(np.int64)

    if k == 0:
        cfg_ctx = np.zeros((B, m), dtype=np.int64)
        cfg_test = np.zeros((B,), dtype=np.int64)
    else:
        cfg_ctx = _compute_parent_cfg(
            X_ctx.reshape(B * m, N), parents_idx
        ).reshape(B, m)
        cfg_test = _compute_parent_cfg(X_mask[:, L - 1, :], parents_idx)

    p_hat = np.empty((B,), dtype=np.float64)
    tot_at_cfg = np.empty((B,), dtype=np.int64)
    for i in range(B):
        tot = np.bincount(cfg_ctx[i], minlength=K).astype(np.float64)
        one = np.bincount(cfg_ctx[i], weights=y_ctx[i], minlength=K).astype(np.float64)
        cfg = int(cfg_test[i])
        den = tot[cfg]
        tot_at_cfg[i] = int(den)
        p_hat[i] = one[cfg] / den if den > 0 else np.nan
    return p_hat, tot_at_cfg


def _cell_counts(rows: np.ndarray, parents_idx: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-episode counts over rows (B, R, N): (#{X_j=1}, #rows) per parent cfg, each (B, 2^k)."""
    B, R, N = rows.shape
    K = 1 << int(np.asarray(parents_idx).size)
    cfg = _compute_parent_cfg(rows.reshape(B * R, N), np.asarray(parents_idx, dtype=np.int64)).reshape(B, R)
    flat = (np.arange(B, dtype=np.int64)[:, None] * K + cfg).ravel()
    n = np.bincount(flat, minlength=B * K).reshape(B, K).astype(np.float64)
    n1 = np.bincount(flat, weights=rows[:, :, j].ravel().astype(np.float64), minlength=B * K).reshape(B, K)
    return n1, n


def _beta_grid_terms(n1: np.ndarray, n0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Under the Uniform(0, CPT_UPPER) prior on p: log marginal likelihood of n1 ones and n0 zeros,
    and the posterior mean of p. Same shape as n1.
    """
    logf = n1[..., None] * _LOG_P + n0[..., None] * _LOG_1MP
    mx = logf.max(axis=-1, keepdims=True)
    w = np.exp(logf - mx)
    s = w.sum(axis=-1)
    log_ml = np.log(s) + mx[..., 0] - np.log(_P_GRID.size)
    return log_ml, (w * _P_GRID).sum(axis=-1) / s


def _posterior_mean_given_parent_set(X_full: np.ndarray, parents_idx: np.ndarray, t: int) -> np.ndarray:
    """Posterior mean of P(X_t=1 | test cfg of parents_idx) from the context rows. (B,)"""
    n1, n = _cell_counts(X_full[:, :-1, :], parents_idx, t)
    cfg = _compute_parent_cfg(X_full[:, -1, :], np.asarray(parents_idx, dtype=np.int64))
    r = np.arange(X_full.shape[0])
    return _beta_grid_terms(n1[r, cfg], n[r, cfg] - n1[r, cfg])[1]


def _family_posterior_predictive(
    X_full: np.ndarray,
    t: int,
    family_parent_idx: Sequence[Sequence[np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bayesian model averaging over a graph family with a uniform prior on the graphs and i.i.d.
    Uniform(0, CPT_UPPER) CPT entries, using exactly what the model sees: columns 0..t of the
    context rows and columns 0..t-1 of the test row.
    Returns (posterior-mean P(X_t=1 | data) (B,), posterior over the graphs (B, n_graphs)).
    """
    B = X_full.shape[0]
    ctx = X_full[:, :-1, :]
    log_ev = np.zeros((B, len(family_parent_idx)))
    preds = np.empty((B, len(family_parent_idx)))
    cache = {}
    for g, parent_idx in enumerate(family_parent_idx):
        for j in range(t + 1):
            key = (j, tuple(np.asarray(parent_idx[j]).tolist()))
            if key not in cache:
                rows = X_full if j < t else ctx  # the test row shows x_j only for j < t
                n1, n = _cell_counts(rows, parent_idx[j], j)
                cache[key] = _beta_grid_terms(n1, n - n1)[0].sum(axis=1)
            log_ev[:, g] += cache[key]
        preds[:, g] = _posterior_mean_given_parent_set(X_full, parent_idx[t], t)
    post = np.exp(log_ev - log_ev.max(axis=1, keepdims=True))
    post /= post.sum(axis=1, keepdims=True)
    return (post * preds).sum(axis=1), post


def evaluate_tv_over_context_with_baselines(
    model: torch.nn.Module,
    template: BNTemplate,
    p1_list_fixed: List[np.ndarray],
    spec: EvalSpec,
    union_parent_idx: Optional[Sequence[np.ndarray]] = None,
    family_parent_idx: Optional[Sequence[Sequence[np.ndarray]]] = None,
    family_true_index: Optional[int] = None,
) -> None:
    """
    Evaluates model, naive baseline (paper-correct: FC MLE), and Bayesian baseline (known DAG).

    Naive: graph-agnostic MLE P(X_t | x_0..x_{t-1}) — conditions on all preceding nodes.
    Bayes: MLE using true parents only. No smoothing; non-finite TV -> 1.0.
    Union Bayes (only if union_parent_idx is given): same MLE, conditioning on
    union_parent_idx[t], column indices of the union of parents of column t over a
    family of training structures.
    If m=0, tv_naive is 1.0. If no context row matches the relevant cfg, TV -> 1.0.

    With family_parent_idx (parent_idx of every graph in the training family), also report
    posterior means under the Uniform(0, CPT_UPPER) CPT prior (no empty-cell penalty):
      bayes_post   true parents
      union_post   union parents (only if union_parent_idx is given)
      family       Bayesian model averaging over the family (uniform graph prior)
      post_true    family posterior of the evaluated graph (family_true_index)
    """
    N = template.num_nodes
    if len(p1_list_fixed) != N:
        raise BNError("p1_list_fixed must have length equal to template.num_nodes")
    num_graphs = p1_list_fixed[0].shape[0]
    for i, parents in enumerate(template.parent_idx):
        k = int(parents.size)
        K = 1 << k
        if p1_list_fixed[i].shape != (num_graphs, K):
            raise BNError(f"p1_list_fixed[{i}] must have shape ({num_graphs},{K}), got {p1_list_fixed[i].shape}")
    if union_parent_idx is not None:
        if len(union_parent_idx) != N:
            raise BNError("union_parent_idx must have length equal to template.num_nodes")
        for t, pidx in enumerate(union_parent_idx):
            if np.any(np.asarray(pidx) >= t):
                raise BNError(f"union_parent_idx[{t}] must only contain columns < {t}")

    rng = np.random.default_rng(spec.seed)

    device = torch.device(spec.device)
    model = model.to(device)
    model.eval()

    out_path = Path(spec.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "context_len",
        "target_index",
        "episode",
        "p_true",
        "y_test",
        "parents_cfg",
        "p_hat_model",
        "tv_model",
        "p_hat_naive",
        "tv_naive",
        "p_hat_bayes",
        "tv_bayes",
    ]
    if union_parent_idx is not None:
        fieldnames += ["p_hat_union_bayes", "tv_union_bayes"]
    if family_parent_idx is not None:
        fieldnames += ["p_hat_bayes_post", "tv_bayes_post", "p_hat_family", "tv_family"]
        if union_parent_idx is not None:
            fieldnames += ["p_hat_union_post", "tv_union_post"]
        if family_true_index is not None:
            fieldnames += ["post_true"]

    if spec.include_kl:
        names = ["model", "naive", "bayes"] + (["union_bayes"] if union_parent_idx is not None else [])
        fieldnames += [f"{prefix}{name}" for name in names
                       for prefix in ("kl_", "kl_uniform_", "kl_clipped_")]
    summary_cols = [key for key in fieldnames if key.startswith(("tv_", "kl_"))]
    fieldnames += ["count_naive", "count_bayes"]
    if union_parent_idx is not None:
        fieldnames += ["count_union_bayes"]
    raw_fieldnames = list(fieldnames)
    raw_path = out_path.with_name(out_path.stem + "_predictions.csv.gz")
    raw_partial = raw_path.with_suffix(raw_path.suffix + ".partial")
    if spec.summary_only:
        fieldnames = ["context_len", "target_index", "num_episodes"] + summary_cols

    with ExitStack() as stack:
        f = stack.enter_context(out_path.open("w", newline=""))
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        raw_writer = writer
        if spec.summary_only:
            raw_file = stack.enter_context(gzip.open(raw_partial, "wt", newline="", compresslevel=3))
            raw_writer = csv.DictWriter(raw_file, fieldnames=raw_fieldnames)
            raw_writer.writeheader()

        for m in spec.context_lens:
            L = int(m) + 1
            remaining = int(spec.num_episodes)
            episode_offset = 0
            sums = {key: np.zeros(N, dtype=np.float64) for key in summary_cols}
            counts = np.zeros(N, dtype=np.int64)

            while remaining > 0:
                B = min(remaining, spec.infer_batch_size)

                graph_ids = rng.integers(0, num_graphs, size=B, dtype=np.int64)
                X_full = sample_many_graphs(
                    template=template,
                    p1_list=p1_list_fixed,
                    graph_ids=graph_ids,
                    num_examples=L,
                    rng=rng,
                )

                for t in range(N):
                    y_test = X_full[:, L - 1, t].astype(np.int64)

                    test_prefix = X_full[:, L - 1, :]
                    parents_idx = template.parent_idx[t]
                    cfg = _compute_parent_cfg(test_prefix, parents_idx)
                    p_true = p1_list_fixed[t][graph_ids, cfg].astype(np.float64)

                    X_out = _build_icl_x(X_full, target_index=t, mask_value=spec.mask_value)
                    x_tensor = torch.as_tensor(X_out, dtype=torch.float32, device=device)
                    with torch.no_grad():
                        if spec.forward_batch_size is None:
                            logits = model(x_tensor)
                        else:
                            logits = torch.cat([model(part) for part in x_tensor.split(spec.forward_batch_size)])
                        p_hat_model = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64)
                    tv_model = _tv_abs_binary_safe(p_hat_model, p_true)

                    p_hat_naive = _naive_graph_agnostic_from_context(X_full, t).astype(np.float64)
                    tv_naive = _tv_abs_binary_safe(p_hat_naive, p_true)
                    if m == 0:
                        tv_naive = np.ones_like(tv_naive)
                    naive_tot = _naive_context_tot_at_prefix(X_full, t)
                    tv_naive = np.where(naive_tot == 0, 1.0, tv_naive)

                    p_hat_bayes, bayes_tot = _mle_given_parent_set(X_full, parents_idx, t)
                    tv_bayes = _tv_abs_binary_safe(p_hat_bayes, p_true)
                    tv_bayes = np.where(bayes_tot == 0, 1.0, tv_bayes)

                    if union_parent_idx is not None:
                        p_hat_union, union_tot = _mle_given_parent_set(X_full, union_parent_idx[t], t)
                        tv_union = _tv_abs_binary_safe(p_hat_union, p_true)
                        tv_union = np.where(union_tot == 0, 1.0, tv_union)

                    extra = {}
                    if family_parent_idx is not None:
                        extra["p_hat_bayes_post"] = _posterior_mean_given_parent_set(X_full, parents_idx, t)
                        extra["p_hat_family"], post = _family_posterior_predictive(X_full, t, family_parent_idx)
                        extra["tv_bayes_post"] = np.abs(extra["p_hat_bayes_post"] - p_true)
                        extra["tv_family"] = np.abs(extra["p_hat_family"] - p_true)
                        if union_parent_idx is not None:
                            extra["p_hat_union_post"] = _posterior_mean_given_parent_set(
                                X_full, union_parent_idx[t], t)
                            extra["tv_union_post"] = np.abs(extra["p_hat_union_post"] - p_true)
                        if family_true_index is not None:
                            extra["post_true"] = post[:, family_true_index]

                    if spec.include_kl:
                        predictions = {"model": p_hat_model, "naive": p_hat_naive, "bayes": p_hat_bayes}
                        if union_parent_idx is not None:
                            predictions["union_bayes"] = p_hat_union
                        extra.update(binary_kl_metrics(p_true, predictions, baseline_eps=spec.baseline_kl_eps))

                    if spec.summary_only:
                        values = {"tv_model": tv_model, "tv_naive": tv_naive, "tv_bayes": tv_bayes}
                        if union_parent_idx is not None:
                            values["tv_union_bayes"] = tv_union
                        values.update({key: value for key, value in extra.items() if key.startswith(("tv_", "kl_"))})
                        for key in summary_cols:
                            sums[key][t] += np.sum(values[key], dtype=np.float64)
                        counts[t] += B

                    for i in range(B):
                        row = {
                            "context_len": int(m),
                            "target_index": int(t),
                            "episode": int(episode_offset + i),
                            "p_true": float(p_true[i]),
                            "y_test": int(y_test[i]),
                            "parents_cfg": int(cfg[i]),
                            "p_hat_model": float(p_hat_model[i]),
                            "tv_model": float(tv_model[i]),
                            "p_hat_naive": float(p_hat_naive[i]),
                            "tv_naive": float(tv_naive[i]),
                            "p_hat_bayes": float(p_hat_bayes[i]),
                            "tv_bayes": float(tv_bayes[i]),
                            "count_naive": int(naive_tot[i]),
                            "count_bayes": int(bayes_tot[i]),
                        }
                        if union_parent_idx is not None:
                            row["p_hat_union_bayes"] = float(p_hat_union[i])
                            row["tv_union_bayes"] = float(tv_union[i])
                            row["count_union_bayes"] = int(union_tot[i])
                        for key, values in extra.items():
                            row[key] = float(values[i])
                        raw_writer.writerow(row)

                episode_offset += B
                remaining -= B

            if spec.summary_only:
                for t in range(N):
                    if counts[t] != spec.num_episodes or counts[t] == 0:
                        raise BNError("Incomplete compact evaluation")
                    writer.writerow({"context_len": int(m), "target_index": t,
                                     "num_episodes": int(counts[t]),
                                     **{key: sums[key][t] / counts[t] for key in summary_cols}})
    if spec.summary_only:
        raw_partial.replace(raw_path)


def evaluate_tv_over_context(
    model: torch.nn.Module,
    template: BNTemplate,
    p1_list_fixed: List[np.ndarray],
    spec: EvalSpec,
) -> None:
    """Writes a CSV with per-episode model predictions and ground truth (no baselines)."""
    N = template.num_nodes
    if len(p1_list_fixed) != N:
        raise BNError("p1_list_fixed must have length equal to template.num_nodes")
    num_graphs = p1_list_fixed[0].shape[0]
    for i, parents in enumerate(template.parent_idx):
        k = int(parents.size)
        K = 1 << k
        if p1_list_fixed[i].shape != (num_graphs, K):
            raise BNError(f"p1_list_fixed[{i}] must have shape ({num_graphs},{K}), got {p1_list_fixed[i].shape}")

    rng = np.random.default_rng(spec.seed)

    device = torch.device(spec.device)
    model = model.to(device)
    model.eval()

    out_path = Path(spec.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "context_len",
        "target_index",
        "episode",
        "p_hat",
        "p_true",
        "tv",
        "y_test",
        "parents_cfg",
    ]

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for m in spec.context_lens:
            L = int(m) + 1
            remaining = int(spec.num_episodes)
            episode_offset = 0

            while remaining > 0:
                B = min(remaining, spec.infer_batch_size)

                graph_ids = rng.integers(0, num_graphs, size=B, dtype=np.int64)

                X_full = sample_many_graphs(
                    template=template,
                    p1_list=p1_list_fixed,
                    graph_ids=graph_ids,
                    num_examples=L,
                    rng=rng,
                )

                for t in range(N):
                    X_out = _build_icl_x(X_full, target_index=t, mask_value=spec.mask_value)

                    y_test = X_full[:, L - 1, t].astype(np.int64)

                    test_prefix = X_full[:, L - 1, :]
                    parents_idx = template.parent_idx[t]
                    cfg = _compute_parent_cfg(test_prefix, parents_idx)
                    p_true = p1_list_fixed[t][graph_ids, cfg].astype(np.float64)

                    x_tensor = torch.as_tensor(X_out, dtype=torch.float32, device=device)
                    with torch.no_grad():
                        logits = model(x_tensor)
                        p_hat = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64)

                    tv = np.abs(p_hat - p_true)

                    for i in range(B):
                        writer.writerow(
                            {
                                "context_len": int(m),
                                "target_index": int(t),
                                "episode": int(episode_offset + i),
                                "p_hat": float(p_hat[i]),
                                "p_true": float(p_true[i]),
                                "tv": float(tv[i]),
                                "y_test": int(y_test[i]),
                                "parents_cfg": int(cfg[i]),
                            }
                        )

                episode_offset += B
                remaining -= B
