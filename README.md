# Transformers Simulate MLE for Sequence Generation in Bayesian Networks

This branch reproduces the final **graph-family experiments**: random DAGs with 7 and 10 nodes,
mixed Chain/Tree/General graphs, and disjoint lag graphs. Models are trained with CE and evaluated with KL.
It includes the theory model (2 layers, 1 head) and GPT-2 (12 layers, 8 heads).
Single-graph and Sachs experiments are maintained separately by the collaborator and are outside this entry point.

## Environment Setup

```bash
uv sync --frozen
source .venv/bin/activate
```

## Reproduce the final figures without training

The repository includes per-seed, per-node results used for the final graph-family figures.
No checkpoints or original cluster paths are needed to plot them:

```bash
python -m final_experiments.plot --output outputs/final_figures
```

This writes PDF and PNG files. Add `--kind paper` or `--kind response` for one document.

| Final document | Figures | Output |
|---|---|---|
| Paper, Section 6.2 | 3, 4 | `random_dag_theory_grid_full`, `mixed_disjoint_theory_grid_full` |
| Paper, Appendix F | 14, 15 | `random_dag_gpt2_grid_full`, `mixed_disjoint_gpt2_grid_full` |
| Response letter | 5, 6 | `random7` / `random10` `*_grid_zoom500_2000` |
| Response letter | 7, 8 | `mixed7` / `disjoint7` `*_grid_zoom300_500` |
| Response letter appendix | 11–14 | The four `*_kl_clip001_grid_full` files |

## Train and evaluate

See [the reproduction guide](final_experiments/README.md) for exact settings, HPO,
checkpoint evaluation, and retained predictions. Training requires a CUDA GPU.
The command below only prints the training command; add `--execute` on a GPU node to run it.

```bash
python -m final_experiments.train train --suite mixed7 --arch theory --seed 1111
```

The final KL protocol clips counting predictions to `[0.01,0.99]`.
Transformer predictions retain only the numerical floor `1e-6`.
This branch contains only the final reproduction workflow and its supporting files.
Earlier exploratory scripts and results remain available in Git history.

## Checks and source export

```bash
python -m final_experiments.test_protocol
python -m final_experiments.export
```

The export includes committed reproduction code, the dependency lock, documentation, and plotting data.
It excludes historical runs, checkpoints, manuscript files, and logs.
The old anonymous links are not required to run this workflow.
See [submission notes](final_experiments/SUBMISSION_NOTES.md) before updating the artifact checklist.
