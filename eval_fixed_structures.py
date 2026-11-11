#!/usr/bin/env python3
"""
Evaluate a trained model on fixed structures (tree, chain, general, or a lag-chain
family; see --graph-family) with the paper-correct naive baseline (graph-agnostic FC MLE)
and the known-DAG Bayesian baseline.

With --union-parents, also report a Bayesian baseline that conditions on the
union of parents of each column over the evaluated family.
"""
from __future__ import annotations

import argparse
import os
from typing import Optional

import torch
import numpy as np

from data import (
    compile_template_from_structure,
    init_graph_params_uniform,
    GRAPH_FAMILIES,
    get_graph_family,
)
from utils import evaluate_tv_over_context_with_baselines, EvalSpec
from utils.trainer import ICLLightningModule


def get_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate model on fixed structures with corrected baselines",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--test-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=9999)
    parser.add_argument("--context-lens", type=int, nargs="+",
                        default=[1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500])
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-nodes", type=int, default=5, choices=[5, 7, 10])
    parser.add_argument("--union-parents", action="store_true",
                        help="Also evaluate the union-of-parents Bayesian baseline "
                             "over the evaluated graph family.")
    parser.add_argument("--graph-family", type=str, default=None, choices=["paper", *GRAPH_FAMILIES],
                        help="Graph family to evaluate (default: the checkpoint's training family, "
                             "or paper = tree/chain/general for older checkpoints).")
    parser.add_argument("--family-bayes", action="store_true",
                        help="Also report posterior-mean baselines (true parents, union parents) and "
                             "Bayesian model averaging over the graph family.")
    parser.add_argument("--summary-only", action="store_true",
                        help="Save per-context/node mean TV and episode counts, using the same evaluation draws.")
    parser.add_argument("--include-kl", action="store_true")
    return parser.parse_args(argv)


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading checkpoint: {args.checkpoint}")
    lit = ICLLightningModule.load_from_checkpoint(args.checkpoint, map_location=device)
    model = lit.model.to(device).eval()
    mask_value = int(lit.hparams.get("mask_value", 0))
    print(f"  arch={lit.hparams.get('arch', 'gpt2')}  loss={lit.hparams.get('loss_type', 'l1')}  "
          f"layers={lit.hparams.n_layer}  embd={lit.hparams.n_embd}  heads={lit.hparams.n_head}  "
          f"mask={mask_value}")

    family = args.graph_family or lit.hparams.get("graph_family", "paper")
    structures, structure_names = get_graph_family(family, args.num_nodes, seed=42)
    print(f"  graph family={family}: {structure_names}")
    templates = [compile_template_from_structure(bn) for bn in structures]

    union_parent_idx = None
    if args.union_parents:
        union_parent_idx = [
            np.unique(np.concatenate([tpl.parent_idx[t] for tpl in templates])).astype(np.int64)
            for t in range(args.num_nodes)
        ]
        print("Union parents per column:")
        for t, pidx in enumerate(union_parent_idx):
            print(f"  column {t}: {pidx.tolist()}")

    param_rng = np.random.default_rng(args.seed)

    for i, (template, name) in enumerate(zip(templates, structure_names)):
        print(f"\n{'='*60}")
        print(f"Evaluating: {name}  (topo={template.topo_nodes})")

        p1_list = init_graph_params_uniform(
            template,
            num_graphs=args.test_size,
            seed=int(param_rng.integers(0, 1_000_000)),
        )

        output_csv = os.path.join(args.output_dir, f"eval_tv_{name}.csv")
        spec = EvalSpec(
            context_lens=args.context_lens,
            num_episodes=args.test_size,
            seed=123 + i * 1000,
            output_csv=output_csv,
            device=device,
            infer_batch_size=args.batch_size,
            mask_value=mask_value,
            summary_only=args.summary_only,
            include_kl=args.include_kl,
        )

        evaluate_tv_over_context_with_baselines(
            model, template, p1_list, spec, union_parent_idx=union_parent_idx,
            family_parent_idx=[tpl.parent_idx for tpl in templates] if args.family_bayes else None,
            family_true_index=i if args.family_bayes else None,
        )
        print(f"  -> {output_csv}")

    print(f"\nDone. Results in {args.output_dir}")


if __name__ == "__main__":
    main()
