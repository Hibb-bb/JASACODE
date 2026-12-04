"""KL convention ported from Hibb-bb/JASACODE commit 00310cf.

Reference is unchanged: synthetic generating CPT. Natural logarithms, epsilon
1e-6, undefined predictions replaced by uniform, clip then renormalize.
"""
import numpy as np

KL_EPS = 1e-6


def kl_divergence_safe(p_true, p_hat, eps=KL_EPS):
    p_true = np.asarray(p_true, dtype=np.float64)
    p_hat = np.asarray(p_hat, dtype=np.float64)
    if p_true.ndim == 1:
        p_true = np.stack([1.0 - p_true, p_true], axis=-1)
        p_hat = np.stack([1.0 - p_hat, p_hat], axis=-1)
    K = p_hat.shape[-1]
    bad = ~np.all(np.isfinite(p_hat), axis=-1, keepdims=True)
    q = np.where(bad, 1.0 / K, p_hat)
    q = np.clip(q, eps, 1.0 - eps)
    q = q / q.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p_true > 0, p_true * (np.log(p_true) - np.log(q)), 0.0)
    return terms.sum(axis=-1)


def binary_kl_metrics(p_true, predictions, baseline_eps=KL_EPS):
    if not 0 < baseline_eps < 0.5:
        raise ValueError("baseline_eps must lie in (0, 0.5)")
    result = {}
    for name, q in predictions.items():
        q = np.asarray(q, dtype=np.float64)
        eps = KL_EPS if name == "model" else baseline_eps
        result[f"kl_{name}"] = kl_divergence_safe(p_true, q, eps=eps)
        result[f"kl_uniform_{name}"] = (~np.isfinite(q)).astype(float)
        result[f"kl_clipped_{name}"] = (np.isfinite(q) & ((q < eps) | (q > 1-eps))).astype(float)
    return result


def plotting_metric(df, metric):
    """Keep existing plotting aggregations/styles; never overwrite source files."""
    if metric == "tv":
        return df
    df = df.copy()
    for name in ("model", "naive", "bayes", "union_bayes"):
        key = f"kl_{name}"
        if key not in df:
            raise ValueError(f"Missing {key}: run KL evaluation/conversion first")
        df[f"tv_{name}"] = df[key]
    return df
