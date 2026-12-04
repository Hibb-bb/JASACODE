# Transformers Simulate MLE for Sequence Generation in Bayesian Networks

This repository contains code to reproduce the experiments in "Transformers Simulate MLE for Sequence Generation in Bayesian Networks". The results in the paper for single-structure training, prediction-task training, and Sachs protein signaling experiments can be reproduced via the following instructions.
For mixed-structure training (Random DAG), please refer to the `mixed-graph-structure` branch.

## Environment Setup

```bash
uv init
uv venv .venv
source .venv/bin/activate
uv sync
```

## Experiments

### Single Structure Training


- Single structure script <br>
```bash
sh single-structure.sh
```

- Prediction task script <br>
```bash
sh pred.sh
```

- Sachs task script <br>
```bash
sh run_sachs.sh
```

results will be stored in the `runs/` folder for each random seed, `quick_plot.py` will aggregate experiments across seeds (see below).
For a single run, 10k steps training takes 5 minutes to finish. The overall process takes roughly 10 minutes including evaluation.

All simulations are done on a single NVIDIA-A100 GPU.

- Training script with dynamic sequence length

```bash
  python train.py \
    --batch-size 16 \
    --min-context-len 50 \
    --max-context-len 500 \
    --graph chain \
    --train-step 10000 \
    --init-lr 1e-4 \
    --train-size 20000 \
    --test-size 5000 \
    --output-dir runs/ \
    --warmup-steps 2000 \
    --min-lr 1e-6 \
    --init-lr 3e-4 \
    --seed 1111
```

- Training script with fixed sequence length

```bash
  python3 train.py \
    --batch-size 64 \
    --context-len 500 \
    --graph chain \
    --train-step 1000 \
    --init-lr 1e-4 \
    --train-size 20000 \
    --test-size 5000 \
    --output-dir runs/ \
    --warmup-steps 2000 \
    --min-lr 1e-6 \
    --init-lr 3e-4 \
    --seed 1234
```

___

### Custom graph structure

To train transformers on custom binary network structure, see `data/graphs.py`

An example of creating sprinkler network

```python
def get_sprinkler(seed=2000):

    rng = np.random.default_rng(seed)
    bn = BinaryBayesNet()
    for n in ["Cloudy", "Sprinkler", "Rain", "Wet Grass"]:
        bn.add_node(n)

    bn.add_edge("Cloudy", "Sprinkler")
    bn.add_edge("Cloudy", "Rain")


    bn.add_edge("Sprinkler", "Wet Grass")
    bn.add_edge("Rain", "Wet Grass")

    bn.set_parents("Cloudy", [])
    bn.set_parents("Sprinkler", ["Cloudy"])
    bn.set_parents("Rain", ["Cloudy"])
    bn.set_parents("Wet Grass", ["Sprinkler", "Rain"])

    # Random CPTs
    bn.set_cpt("Cloudy", random_binary_cpt(0, rng))
    bn.set_cpt("Sprinkler", random_binary_cpt(1, rng))
    bn.set_cpt("Rain", random_binary_cpt(1, rng))
    bn.set_cpt("Wet Grass", random_binary_cpt(2, rng))

    return bn
```

Next, modify `train.py` so it imports `get_sprinkler` from `data/graphs.py`.

## Outputs

| File | Use |
|------|-----|
| `quick_plot.py` | Single structure Mean ± std over five seeds from eval CSVs → figure under `imgs/`. |
| `quick_plot_sachs.py` | Same style for real-Sachs eval outputs (e.g. under `runs/sachs_real_eval/…`). |
| `plot_loss.py` | Loss and TV from Lightning `metrics.csv`. |
| `plot_loss_runs.sh` | Calls `plot_loss.py` for tree / chain / general paths aligned with `pred.sh` defaults. |
| `plot_rebuttal.py` | Rebuttal runs (`runs_rebuttal/`) → per-config 2x2 figures; `--metric {tv,kl}`, `--loss {tv,bce}`, `--x-range MIN MAX`. |
| `plot_grid.py` | 3x2 grid (rows chain / tree / general, columns 5 / 7 nodes) of the theory-model 2x2 blocks. |
| `plot_grid_sachs.py` | 3x2 grid of six Sachs conditions, one 2x2 block per condition. |

___

## Rebuttal experiments (theory architecture + prediction objective)

Two additions address the second-round review:

1. **Theorem 4.1 architecture.** `--arch theory` in `train.py` / `train_pred.py` selects
   `TheoryTransformerBinaryHead` (`model/models.py`): one-hot input, width `(2N+1)d` by default,
   two layers of single-head softmax attention (token never attends to itself) + square ReLU
   feed-forward, residual connections, no LayerNorm / dropout / positional embedding, linear readout.
   `--n-head`, `--n-embd`, `--num-layers` also apply to the GPT-2 block (`--arch gpt2`, default).
2. **Prediction objective.** `train_pred.py` trains with cross-entropy on the realized target value.
   `--cpt-prior uniform` (default) uses the same U(0.1,0.9) CPT prior as the main experiments;
   `--seeds` and `--no-plot` allow one seed per SLURM task.

Note: the GPT-2 "non-causal" patch now passes an explicit 4D all-zeros mask; with
`transformers>=4.4x` flipping `attn.is_causal` alone leaves the model causal.

```bash
python slurm/make_configs.py                                   # writes slurm/configs/*.txt
sbatch --array=1-15 slurm/array.sbatch slurm/configs/A2.txt     # one (graph, seed) per task
python plot_rebuttal.py                                        # -> imgs/rebuttal/, summary.csv
```

| config | script | model | loss |
|---|---|---|---|
| ref | train.py | gpt2 L4 H8 D256 | TV |
| A1 | train.py | gpt2 L2 H1 D256 | TV |
| A2 (+w64, w256) | train.py | theory L2 H1 | TV |
| B | train_pred.py | gpt2 L4 H8 D256 | cross-entropy |
| C1 | train_pred.py | gpt2 L2 H1 D256 | cross-entropy |
| C2 (+w256) | train_pred.py | theory L2 H1 | cross-entropy |
| A2_alt | train.py | theory L2 H1 (tree5, chain5, general7) | TV |
| C2_alt | train_pred.py | theory L2 H1 (tree5, chain5, general7) | cross-entropy |
| sachs_thm_ce_ts5000 | train_sachs.py | theory L2 H1 D69 (Sachs, K=3) | cross-entropy |

Outputs land in `runs_rebuttal/{tv,bce}/<graph>/seed_<s>/<ctx>/<model_tag>/...`.

### Cross-entropy training of the theory model (main results)

The main results train the Theorem 4.1 model (`--arch theory`, 2 layers, 1 head, width `(2N+1)d`)
with the cross-entropy loss on the realized target value, and evaluate with
KL(p_true || p_hat) in nats (predictions clipped to [1e-6, 1-1e-6]; an undefined
count-based baseline is replaced by the uniform distribution). TV results go in the appendix.

- Single structure training (graphs: `chain`, `tree`, `general` (5 node), `chain5`, `tree5`, `general7`) <br>
```bash
  python train_pred.py \
    --arch theory \
    --num-layers 2 \
    --batch-size 128 \
    --context-len 500 \
    --train-step 50000 \
    --train-size 20000 \
    --test-size 5000 \
    --warmup-steps 2000 \
    --min-lr 1e-6 \
    --init-lr 3e-4 \
    --cpt-prior uniform \
    --no-plot \
    --output-dir runs_rebuttal/bce \
    --graph chain \
    --seeds 1111
```
or submit all graphs x 5 seeds:
```bash
sbatch --array=1-15 slurm/array.sbatch slurm/configs/C2.txt       # tree, chain (7 node), general (5 node)
sbatch --array=1-15 slurm/array.sbatch slurm/configs/C2_alt.txt   # tree5, chain5, general7
```

- Sachs task with cross-entropy (`--loss ce`), then evaluation on the real conditions <br>
```bash
  python train_sachs.py \
    --arch theory \
    --loss ce \
    --num-layers 2 \
    --train-step 100000 \
    --batch-size 64 \
    --context-len 1000 \
    --train-size 5000 \
    --seed 1111 \
    --output-dir runs_sachs_thm

  python eval_sachs_real.py \
    --ckpt-path runs_sachs_thm/sachs/seed_1111/1000/theory_L2H1D69_ce/5000/logs/version_<v>/checkpoints/best.ckpt \
    --disc-data-dir Sachs/disc_data \
    --output-dir runs_sachs_thm/kl/real_theory_L2H1D69_ce_ts5000/seed_1111 \
    --seed 1111
```
or `sbatch --array=1-5 slurm/array.sbatch slurm/configs/sachs_thm_ce_ts5000.txt` (training + TV evaluation),
then `sbatch --array=1-15 slurm/array.sbatch slurm/configs/sachs_kl_eval.txt` (KL re-evaluation of all Sachs theory checkpoints).

- Figures (KL; use `--metric tv` for the TV versions and `--x-range 300 500` for the zoomed-in versions) <br>
```bash
python plot_rebuttal.py --metric kl --loss bce --out imgs/rebuttal_kl_bce              # one 2x2 figure per graph
python plot_grid.py --loss bce --metric kl --out figures_thm/grid/kl_ce.png           # 3x2 grid, CE-trained
python plot_grid.py --loss tv  --metric kl --out figures_thm/grid/kl_trained_tv.png   # 3x2 grid, TV-trained
python quick_plot_sachs.py --metric kl \
    --base-dir runs_sachs_thm/kl/real_theory_L2H1D69_ce_ts5000 \
    --out-dir imgs/sachs_kl/real_theory_L2H1D69_ce_ts5000                             # one figure per condition
python plot_grid_sachs.py --metric kl --out figures_thm/grid/sachs_kl_ce.png          # 3x2 grid of six conditions
```
