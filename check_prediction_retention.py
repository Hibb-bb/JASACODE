"""Verify compact evaluations retain probabilities/counts and reproduce their summaries."""
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import torch
from data import get_graph_family, compile_template_from_structure, init_graph_params_uniform
from utils.evaluate import EvalSpec, evaluate_tv_over_context_with_baselines

class Model(torch.nn.Module):
    def forward(self, x):
        return torch.full((x.shape[0],), -.4)

with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as temp:
    tpl = compile_template_from_structure(get_graph_family("paper", 7, seed=42)[0][0])
    params = init_graph_params_uniform(tpl, num_graphs=19, seed=42)
    for compact in (False, True):
        path = Path(temp) / f"eval_{compact}.csv"
        evaluate_tv_over_context_with_baselines(Model(), tpl, params,
            EvalSpec(context_lens=[1, 5], num_episodes=13, infer_batch_size=5, seed=123,
                output_csv=str(path), device="cpu", summary_only=compact, include_kl=True),
            union_parent_idx=[np.arange(t) for t in range(7)])
    original = pd.read_csv(Path(temp)/"eval_False.csv")
    retained = pd.read_csv(Path(temp)/"eval_True_predictions.csv.gz")
    pd.testing.assert_frame_equal(original, retained)
    summary = pd.read_csv(Path(temp)/"eval_True.csv").set_index(["context_len","target_index"])
    cols = [c for c in retained if c.startswith(("tv_","kl_"))]
    expected = retained.groupby(["context_len","target_index"])[cols].mean()
    np.testing.assert_allclose(summary.loc[expected.index, cols], expected, atol=1e-12)
    assert len(retained)==2*7*13 and (summary.num_episodes==13).all()
    assert not list(Path(temp).glob("*.partial"))
    assert retained.count_naive.between(0, retained.context_len).all()
    print("PASS: retained raw rows match full evaluation, compact means, counts, and uneven batches", flush=True)
