"""
Training script for random DAG structures.

Each batch samples a fresh Erdos-Renyi DAG with N nodes and edge probability p.
All B examples in the batch share the DAG structure but have independent CPTs.
The transformer learns to predict P(X_target=1 | parent_config) from context.

With --graph-family complementary, each batch instead uses one of the two
complementary DAGs in data/complementary_graphs.py, and evaluation is on
those two graphs.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
from typing import Optional
import os

import torch
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint

import numpy as np

from data import (
    compile_template_from_structure,
    init_graph_params_uniform,
    sample_random_dag,
    RandomDAGBatchSpec,
    RandomDAGICLDataset,
    # Fixed structures for generalization evaluation
    get_mixed_graph_structures,
    get_mixed_graph_structures_5node,
    get_mixed_graph_structures_10node,
    get_structure_names,
    get_complementary_pair_templates,
    get_complementary_pair_names,
)
from utils import ICLLightningModule, evaluate_tv_over_context_with_baselines, EvalSpec


def get_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train transformer on random DAG structures",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data / batch
    parser.add_argument("--graph-family", type=str, default="random",
                        choices=["random", "complementary"],
                        help="random: Erdos-Renyi DAG per batch. complementary: one of "
                             "the two complementary DAGs per batch (edge-prob args ignored).")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Number of graphs per batch (B).")
    parser.add_argument("--num-nodes", type=int, default=5,
                        help="Number of nodes per DAG (N).")
    parser.add_argument("--edge-prob", type=float, default=None,
                        help="Fixed edge probability. If None, use --edge-prob-min/max.")
    parser.add_argument("--edge-prob-min", type=float, default=0.1,
                        help="Min edge probability (used when --edge-prob is None).")
    parser.add_argument("--edge-prob-max", type=float, default=0.8,
                        help="Max edge probability (used when --edge-prob is None).")
    parser.add_argument("--context-len", type=int, default=None,
                        help="Fixed context length. If None, use dynamic sampling.")
    parser.add_argument("--min-context-len", type=int, default=5,
                        help="Min context length for dynamic sampling.")
    parser.add_argument("--max-context-len", type=int, default=500,
                        help="Max context length for dynamic sampling.")
    parser.add_argument("--no-ensure-connected", action="store_true",
                        help="Disable connectivity guarantee (allow isolated nodes).")

    # Training
    parser.add_argument("--train-step", type=int, default=100_000,
                        help="Number of training steps.")
    parser.add_argument("--init-lr", type=float, default=3e-4,
                        help="Initial learning rate.")
    parser.add_argument("--warmup-steps", type=int, default=1000,
                        help="Warmup steps for LR scheduler.")
    parser.add_argument("--min-lr", type=float, default=0.0,
                        help="Minimum learning rate for cosine decay.")

    # Model / loss (None -> per-arch default: gpt2 12L/8H/256/0.1/mask 0, theory 2L/1H/(2N+1)*2/0/mask -1)
    parser.add_argument("--arch", type=str, default="gpt2", choices=["gpt2", "theory"],
                        help="gpt2: NonCausalGPT2BinaryHead. theory: Theorem 4.1 construction.")
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--n-head", type=int, default=None)
    parser.add_argument("--n-embd", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--mask-value", type=int, default=None,
                        help="Fill value for hidden entries; the theory model needs a negative value.")
    parser.add_argument("--loss", type=str, default="tv", choices=["tv", "ce"],
                        help="tv: L1 to the parent-count MLE label. ce: BCE on the realized target value.")

    # Validation (held-out random DAGs, same for every run)
    parser.add_argument("--val-batches", type=int, default=0,
                        help="Number of fixed validation batches (0 disables validation).")
    parser.add_argument("--val-batch-size", type=int, default=64)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--val-seed", type=int, default=424242)

    # Evaluation
    parser.add_argument("--test-size", type=int, default=5000,
                        help="Number of test graph instances per fixed structure.")
    parser.add_argument("--num-eval-dags", type=int, default=20,
                        help="Number of random DAGs to evaluate on.")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Train/checkpoint only; evaluate selected HPO settings later.")
    parser.add_argument("--eval-checkpoint", type=str, default=None,
                        help="Evaluate this checkpoint without training; pass its original seed and setup.")
    parser.add_argument("--summary-only", action="store_true",
                        help="Save per-context/node mean TV and counts rather than individual predictions.")
    parser.add_argument("--eval-context-lens", type=int, nargs="+",
                        default=[1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500])
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--union-fully-connected", action="store_true",
                        help="Evaluate the random training-family union (all preceding nodes).")
    parser.add_argument("--no-progress-bar", action="store_true")
    parser.add_argument("--include-kl", action="store_true")

    # Output / misc
    parser.add_argument("--output-dir", type=str, default="outputs_random_dag",
                        help="Directory to save checkpoints and logs.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed.")
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Path to checkpoint to resume training from.")

    args = parser.parse_args(argv)
    if args.eval_checkpoint and args.skip_eval:
        parser.error("--eval-checkpoint and --skip-eval are mutually exclusive")
    if args.union_fully_connected and args.graph_family != "random":
        parser.error("--union-fully-connected is for the random-DAG family only")

    is_theory = args.arch == "theory"
    if args.num_layers is None:
        args.num_layers = 2 if is_theory else 12
    if args.n_head is None:
        args.n_head = 1 if is_theory else 8
    if args.n_embd is None:
        args.n_embd = (2 * args.num_nodes + 1) * 2 if is_theory else 256
    if args.dropout is None:
        args.dropout = 0.0 if is_theory else 0.1
    if args.mask_value is None:
        args.mask_value = -1 if is_theory else 0
    if is_theory and args.mask_value >= 0:
        parser.error("--arch theory requires a negative --mask-value")
    return args


def build_val_batches(args, spec):
    """Fixed validation batches from held-out random DAGs (seeded independently of --seed)."""
    val_spec = dataclasses.replace(spec, batch_graphs=args.val_batch_size)
    val_ds = RandomDAGICLDataset(seed=args.val_seed, spec=val_spec, return_full=False)
    return list(itertools.islice(iter(val_ds), args.val_batches))


# ====================================================================== #
#  Evaluation helpers                                                      #
# ====================================================================== #

def evaluate_on_fixed_structures(args, model, run_dir, named_templates=None):
    """
    Evaluate on fixed structures: tree/chain/general by default, or on the
    given list of (name, BNTemplate) pairs.
    """
    print("\n" + "=" * 70)
    print("EVALUATING ON FIXED STRUCTURES (generalization test)")
    print("=" * 70)

    if named_templates is None:
        N = args.num_nodes
        if N == 5:
            structures = get_mixed_graph_structures_5node(seed=args.seed + 5000)
        elif N == 7:
            structures = get_mixed_graph_structures(seed=args.seed + 5000)
        elif N == 10:
            structures = get_mixed_graph_structures_10node(seed=args.seed + 5000)
        else:
            print(f"  Skipping fixed-structure eval (no predefined structures for N={N})")
            return None
        named_templates = [
            (name, compile_template_from_structure(bn))
            for bn, name in zip(structures, get_structure_names())
        ]

    eval_dir = os.path.join(run_dir + "_eval", "fixed_structures")
    os.makedirs(eval_dir, exist_ok=True)

    param_rng = np.random.default_rng(args.seed + 2000)

    for name, template in named_templates:
        print(f"\n  {name}: {template.num_nodes} nodes, topo={template.topo_nodes}")

        p1_list = init_graph_params_uniform(
            template, num_graphs=args.test_size,
            seed=int(param_rng.integers(0, 1_000_000)),
        )

        output_csv = os.path.join(eval_dir, f"eval_tv_{name}.csv")
        eval_spec = EvalSpec(
            context_lens=args.eval_context_lens,
            num_episodes=args.test_size,
            seed=123,
            output_csv=output_csv,
            device="cuda" if torch.cuda.is_available() else "cpu",
            infer_batch_size=args.eval_batch_size,
            mask_value=args.mask_value,
            summary_only=args.summary_only,
            include_kl=getattr(args, "include_kl", False),
        )
        union = [np.arange(j, dtype=np.int64) for j in range(args.num_nodes)] if args.union_fully_connected else None
        evaluate_tv_over_context_with_baselines(model, template, p1_list, eval_spec, union_parent_idx=union)
        print(f"  -> {output_csv}")

    return eval_dir


def evaluate_on_random_dags(args, model, run_dir):
    """Evaluate on freshly sampled random DAGs."""
    print("\n" + "=" * 70)
    print("EVALUATING ON RANDOM DAGs")
    print("=" * 70)

    N = args.num_nodes
    eval_dir = os.path.join(run_dir + "_eval", "random_dags")
    os.makedirs(eval_dir, exist_ok=True)

    eval_rng = np.random.default_rng(args.seed + 3000)

    for dag_idx in range(args.num_eval_dags):
        # Sample edge probability from the training range
        if args.edge_prob is not None:
            p_edge = args.edge_prob
        else:
            p_edge = float(eval_rng.uniform(args.edge_prob_min, args.edge_prob_max))

        ensure_connected = not args.no_ensure_connected
        dag = sample_random_dag(N, p_edge, eval_rng,
                                ensure_connected=ensure_connected)
        template = compile_template_from_structure(dag)

        num_edges = sum(len(pidx) for pidx in template.parent_idx)
        print(f"\n  DAG {dag_idx}: p_edge={p_edge:.2f}, edges={num_edges}, "
              f"topo={template.topo_nodes}")

        p1_list = init_graph_params_uniform(
            template, num_graphs=args.test_size,
            seed=int(eval_rng.integers(0, 1_000_000)),
        )

        output_csv = os.path.join(eval_dir, f"eval_tv_dag{dag_idx}_p{p_edge:.2f}.csv")
        eval_spec = EvalSpec(
            context_lens=args.eval_context_lens,
            num_episodes=args.test_size,
            seed=123,
            output_csv=output_csv,
            device="cuda" if torch.cuda.is_available() else "cpu",
            infer_batch_size=args.eval_batch_size,
            mask_value=args.mask_value,
            summary_only=args.summary_only,
            include_kl=getattr(args, "include_kl", False),
        )
        union = [np.arange(j, dtype=np.int64) for j in range(N)] if args.union_fully_connected else None
        evaluate_tv_over_context_with_baselines(model, template, p1_list, eval_spec, union_parent_idx=union)
        print(f"  -> {output_csv}")

    return eval_dir


# ====================================================================== #
#  Main                                                                    #
# ====================================================================== #

def main():
    print("Getting arguments...")
    args = get_args()

    N = args.num_nodes
    print(f"Random DAG training: N={N} nodes, graph family={args.graph_family}")

    family_templates = None
    if args.graph_family == "complementary":
        family_templates = list(zip(get_complementary_pair_names(),
                                    get_complementary_pair_templates(N)))
        edge_str = "complementary"
        for name, tpl in family_templates:
            print(f"  {name} parents per column: {[p.tolist() for p in tpl.parent_idx]}")
    elif args.edge_prob is not None:
        edge_str = f"p={args.edge_prob}"
        print(f"  Edge probability: {args.edge_prob} (fixed)")
    else:
        edge_str = f"p={args.edge_prob_min}to{args.edge_prob_max}"
        print(f"  Edge probability: Uniform({args.edge_prob_min}, {args.edge_prob_max})")

    ensure_connected = not args.no_ensure_connected
    print(f"  Connectivity guarantee: {ensure_connected}")

    pl.seed_everything(args.seed, workers=False)

    context_str = str(args.context_len) if args.context_len is not None else f"{args.min_context_len}to{args.max_context_len}"
    if family_templates is not None:
        run_name = f"comp_seed{args.seed}_{N}nodes_ctx{context_str}"
    else:
        conn_tag = "" if ensure_connected else "_noconn"
        run_name = f"rdag_seed{args.seed}_{N}nodes_{edge_str}_ctx{context_str}{conn_tag}"
    run_dir = os.path.join(args.output_dir, run_name)

    if args.eval_checkpoint:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        lit = ICLLightningModule.load_from_checkpoint(args.eval_checkpoint, map_location=device)
        expected = {"input_dim": N + 1, "arch": args.arch, "n_layer": args.num_layers,
                    "n_head": args.n_head, "n_embd": args.n_embd,
                    "loss_type": "l1" if args.loss == "tv" else "ce"}
        for key, value in expected.items():
            if lit.hparams.get(key) != value:
                raise ValueError(f"Checkpoint {key} does not match requested evaluation")
        args.mask_value = int(lit.hparams.get("mask_value", args.mask_value))
        trained_model = lit.model.to(device).eval()
        if family_templates is None:
            evaluate_on_random_dags(args, trained_model, run_dir)
        evaluate_on_fixed_structures(args, trained_model, run_dir, named_templates=family_templates)
        print(f"Evaluation complete: {run_dir}_eval")
        return

    # ---- Build batch spec
    print("Creating batch specification...")
    if args.context_len is not None:
        print(f"  Context length: {args.context_len} (fixed)")
        spec = RandomDAGBatchSpec(
            batch_graphs=args.batch_size,
            num_nodes=N,
            edge_prob=args.edge_prob if args.edge_prob is not None else 0.5,
            edge_prob_min=None if args.edge_prob is not None else args.edge_prob_min,
            edge_prob_max=None if args.edge_prob is not None else args.edge_prob_max,
            num_example=args.context_len,
            ensure_connected=ensure_connected,
            mask_value=args.mask_value,
            dtype=torch.long,
            device=None,
        )
    else:
        if args.min_context_len >= args.max_context_len:
            raise ValueError("min_context_len must be < max_context_len")
        print(f"  Context length: {args.min_context_len} to {args.max_context_len} (dynamic)")
        spec = RandomDAGBatchSpec(
            batch_graphs=args.batch_size,
            num_nodes=N,
            edge_prob=args.edge_prob if args.edge_prob is not None else 0.5,
            edge_prob_min=None if args.edge_prob is not None else args.edge_prob_min,
            edge_prob_max=None if args.edge_prob is not None else args.edge_prob_max,
            num_example=None,
            min_context_len=args.min_context_len,
            max_context_len=args.max_context_len,
            ensure_connected=ensure_connected,
            mask_value=args.mask_value,
            dtype=torch.long,
            device=None,
        )

    # ---- Dataset
    print("Creating random DAG dataset...")
    train_ds = RandomDAGICLDataset(
        seed=args.seed, spec=spec,
        templates=[tpl for _, tpl in family_templates] if family_templates else None,
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=None,
        num_workers=4,
        pin_memory=True,
    )

    # ---- Model
    input_dim = N + 1  # N nodes + 1 target index feature

    if args.context_len is not None:
        max_seq_len = args.context_len + 1
    else:
        max_seq_len = args.max_context_len + 1
    max_seq_len = max(max_seq_len, 501)

    lit = ICLLightningModule(
        input_dim=input_dim,
        init_lr=args.init_lr,
        weight_decay=1e-2,
        max_steps=args.train_step,
        warmup_steps=args.warmup_steps,
        min_lr=args.min_lr,
        loss_type="l1" if args.loss == "tv" else "ce",
        arch=args.arch,
        n_embd=args.n_embd,
        n_layer=args.num_layers,
        n_head=args.n_head,
        dropout=args.dropout,
        max_seq_len=max_seq_len,
        disable_causal=True,
        mask_value=args.mask_value,
        graph_family=args.graph_family,
    )

    # ---- Logging + Trainer
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "training_protocol.json"), "w") as handle:
        json.dump({"git_commit": os.environ.get("GIT_COMMIT"), "args": vars(args)}, handle, indent=2)
        handle.write("\n")

    logger = CSVLogger(save_dir=run_dir, name="logs")
    val_loader = None
    val_kwargs = {}
    if args.val_batches > 0:
        print(f"Building {args.val_batches} validation batches "
              f"(batch {args.val_batch_size}, seed {args.val_seed})...")
        val_loader = torch.utils.data.DataLoader(
            build_val_batches(args, spec), batch_size=None, num_workers=0,
        )
        val_kwargs = {"val_check_interval": args.val_every, "check_val_every_n_epoch": None}
    ckpt_cb = ModelCheckpoint(
        monitor="val/tv_true" if val_loader is not None else "train/loss",
        mode="min", save_top_k=1, filename="best",
    )

    print("Creating trainer...")
    torch.set_float32_matmul_precision("high")

    trainer = Trainer(
        **val_kwargs,
        callbacks=[ckpt_cb],
        max_steps=args.train_step,
        accelerator="auto",
        devices="auto",
        logger=logger,
        log_every_n_steps=100,
        enable_checkpointing=True,
        enable_progress_bar=not args.no_progress_bar,
        default_root_dir=run_dir,
        gradient_clip_val=1.0,
    )

    print("=" * 70)
    print("TRAINING")
    print("=" * 70)
    print(f"  Batch size:      {args.batch_size}")
    print(f"  Nodes:           {N}")
    print(f"  Edge prob:       {edge_str}")
    print(f"  Context:         {context_str}")
    print(f"  Training steps:  {args.train_step}")
    print(f"  Model:           {args.arch} L={args.num_layers} H={args.n_head} "
          f"D={args.n_embd} dropout={args.dropout} mask={args.mask_value}")
    print(f"  Loss:            {args.loss}")
    print(f"  Output:          {run_dir}")

    if args.resume_from:
        print(f"\n  Resuming from checkpoint: {args.resume_from}")
        trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader,
                    ckpt_path=args.resume_from)
    else:
        trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader)

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)

    # ---- Load best checkpoint
    best_ckpt_path = ckpt_cb.best_model_path
    print(f"  Best checkpoint: {best_ckpt_path}")
    print(f"  Best {ckpt_cb.monitor}: {ckpt_cb.best_model_score:.6f}")
    if args.skip_eval:
        print("Evaluation deferred until HPO selection.")
        return

    lit_best = ICLLightningModule.load_from_checkpoint(best_ckpt_path)
    trained_model = lit_best.model
    trained_model.eval()

    # ---- Evaluation
    if family_templates is not None:
        # Evaluate on the training family itself
        evaluate_on_fixed_structures(args, trained_model, run_dir,
                                     named_templates=family_templates)
    else:
        # 1. Evaluate on random DAGs
        evaluate_on_random_dags(args, trained_model, run_dir)

        # 2. Evaluate on fixed structures (generalization)
        evaluate_on_fixed_structures(args, trained_model, run_dir)

    print("\n" + "=" * 70)
    print("ALL DONE!")
    print("=" * 70)
    print(f"  Run directory:  {run_dir}")
    print(f"  Eval directory: {run_dir}_eval/")


if __name__ == "__main__":
    print("Starting random DAG training...")
    main()
