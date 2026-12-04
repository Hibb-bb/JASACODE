# Graph-family reproduction

Run commands from the repository root. These entry points retain the existing training code,
architecture, sampler, and loss used in the reported experiments.

## Final settings

| Setting | Value |
|---|---|
| Suites | `mixed7`, `disjoint7`, `random7`, `random10` |
| Training loss | Binary cross-entropy on the realized target value |
| Steps / training context | 50,000 / 500 examples |
| Optimizer / weight decay | AdamW / 0.01 |
| LR schedule | 2,000-step warmup, cosine decay to `1e-6` |
| HPO | Batch `{16,64}` × initial LR `{1e-4,3e-4,1e-3}` |
| Selection | Minimum `val/tv_true`, seed 1111; validation every 1,000 steps |
| Validation | 48 fixed batches of 64 |
| Final seeds | 1111, 2222, 3333 |
| Selected theory setting | Batch 64, initial LR `1e-3`, for all four suites |
| Selected GPT-2 setting | Batch 64, initial LR `1e-4`, for all four suites |
| Theory | 2 layers, 1 head, width `(2M+1)*2`: 30 for 7 nodes, 42 for 10 nodes |
| GPT-2 | 12 layers, 8 heads, width 256, dropout 0.1 |
| Evaluation | 5,000 episodes per context and target node |
| Error bars | Sample standard deviation across the three seed means |

Training with CE and selecting by validation TV are distinct steps. Test KL does not select configurations.
Mixed and disjoint training use 20,000 CPT collections per graph.
Random-DAG training draws an edge probability uniformly from `[0.7,1.0]` per batch,
samples forward edges, and adds edges to remove isolated nodes. It draws CPTs online.
Synthetic CPT entries in this branch are uniform on `[0,0.5)` (`data/bn_template.py`).
Do not substitute a different prior from a single-graph branch.

Each context comes from one graph and one CPT collection. Mixed batches contain contexts from all three graphs.
The disjoint graphs have edges `j-k -> j` for `k=1,2,3`.
The input builder masks future nodes in context rows and the target plus future nodes in the query row.
The theory model uses mask value -1. GPT-2 uses 0.
The GPT-2 implementation is retained as used in the runs. Its class name includes `NonCausal`,
but the best-effort mask patch depends on the Transformers version. Use the dependency lock;
do not substitute a different attention mask when reproducing the results.

## Train the selected configurations

Run all three seeds on a GPU node:

```bash
for seed in 1111 2222 3333; do
  python -m final_experiments.train train --suite mixed7 --arch theory --seed "$seed" --execute
done
```

Replace `mixed7` with another suite. Replace `theory` with `gpt2` for Appendix F.
The output root is `runs/final_reproduction`; use `--root PATH` to change it.
The entry point refuses to overwrite an existing training log directory.

## Repeat HPO

```bash
for index in 0 1 2 3 4 5; do
  python -m final_experiments.train train --suite mixed7 --arch theory --grid-index "$index" --execute
done
python -m final_experiments.train select --suite mixed7 --arch theory
for seed in 2222 3333; do
  python -m final_experiments.train train --suite mixed7 --arch theory --seed "$seed" --use-selection --execute
done
```

Repeat per suite and architecture. Stage one already supplies seed 1111 for the selected configuration.
Do not run both selected training and HPO into the same populated output root.
Hardware and library differences can change selection in a fresh HPO run.

## Evaluate checkpoints

```bash
python -m final_experiments.evaluate \
  --checkpoint runs/final_reproduction/mixed7/theory/bs64_lr0.001/mixed_seed1111_ctx500_train20000/logs/version_0/checkpoints/best.ckpt \
  --suite mixed7 --seed 1111 --output outputs/evaluation/mixed7/theory/1111
```

Repeat for each suite, architecture, and seed. Use an empty output directory for each run.
Only load trusted checkpoints. Checkpoints are not included in the source export.
The evaluator checks the architecture and CE objective before inference.

The reference `p_true` is the generating CPT probability for the query's true-parent configuration.
Naive counts matching values of all preceding nodes. Bayes counts matching true parents.
The union-parent baseline counts matching parents from the union of the small training family.
For random DAGs this union equals all preceding nodes, so only Naive is shown.
Empty counting cells use probability 0.5 for KL, then counting probabilities are clipped to `[0.01,0.99]`.
Transformer probabilities use only numerical clipping at `1e-6`. The reference is unchanged.
KL uses natural logarithms. Historical TV fields retain the empty-cell penalty of 1.

The evaluator writes compact CSVs and per-example `*_predictions.csv.gz` files.
These retain reference probabilities, predictions, matching counts, context lengths, nodes, and episode identifiers.
`provenance.json` records the seed and checkpoint hash. Keep these files for future metric changes.

Mixed/disjoint evaluation covers contexts `1,2,5,10,20,50,100,200,300,400,500`.
Random-DAG evaluation adds `600,800,1000,1200,1400,1600,1800,2000`.
Random-DAG models are evaluated on fixed Chain/Tree/General graphs, not an average over random test DAGs.
Long-context evaluation extends fixed GPT-2 attention buffers, not learned weights. It does not retrain.
Simulation batches stay at 512; `--forward-batch-size` changes inference memory without changing simulation draws.

## Plot fresh results

```bash
python -m final_experiments.collect --root outputs/evaluation --output outputs/new_results.csv
python -m final_experiments.plot --source outputs/new_results.csv --output outputs/new_figures
```

Collection expects all 24 completed runs under `<suite>/<arch>/<seed>`.
The bundled `results/plotted_data.csv` reproduces recorded figures without training or checkpoints.
It contains aggregates, not raw predictions, so it cannot support new smoothing metrics.
Curves average nodes within each seed before averaging seeds.
Full grids use an averaged-node y-axis of `[0,0.8]`; values outside it are not displayed.
Insets show 500–2000 contexts for random DAGs and 300–500 for the small families.

## Quest

Run training and full inference on allocated GPU nodes. For the CPU checks and all plots:

```bash
sbatch --export=ALL,GIT_COMMIT=$(git rev-parse HEAD) final_experiments/check_job.sh
```

This job does not train a model. Full HPO requires many GPU runs, not a one-hour CPU workflow.
The historical four-worker loader and its seed behavior are preserved for reproduction.
