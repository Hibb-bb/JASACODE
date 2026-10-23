#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=comp_pair_10n
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_comp10_%A_%a.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_comp10_%A_%a.err
#SBATCH --time=03:00:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Train on the complementary two-graph family (data/complementary_graphs.py),
# 10 nodes, with the same hyperparameters as the 10-node dense random-DAG runs,
# then evaluate on graph_a and graph_b with the naive and Bayes baselines.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

SEEDS=(1111 2222 3333)
seed=${SEEDS[$SLURM_ARRAY_TASK_ID]}

NUM_NODES=10
OUTPUT_DIR=runs/best/comp_pair_${NUM_NODES}nodes_ctx500
RUN_DIR=${OUTPUT_DIR}/comp_seed${seed}_${NUM_NODES}nodes_ctx500

TRAIN_ARGS=(
  --graph-family complementary
  --batch-size 16
  --num-nodes "$NUM_NODES"
  --context-len 500
  --train-step 50000
  --init-lr 3e-4
  --warmup-steps 2000
  --min-lr 1e-6
  --test-size 5000
  --output-dir "$OUTPUT_DIR"
  --seed "$seed"
)

echo "=========================================="
echo "Complementary pair training: ${NUM_NODES} nodes, seed=${seed}"
echo "Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  Node: ${SLURM_NODELIST}  Date: $(date)"
echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Python: $(command -v python)"
echo "Command: $(command -v python) ${PROJECT}/train_random_dag.py ${TRAIN_ARGS[*]}"
echo "=========================================="

python "${PROJECT}/train_random_dag.py" "${TRAIN_ARGS[@]}"

echo "Command: $(command -v python) ${PROJECT}/plot_training_loss.py --metrics_csv ${RUN_DIR}/logs/version_0/metrics.csv -o ${RUN_DIR}/training_loss_plot.png"
python "${PROJECT}/plot_training_loss.py" \
  --metrics_csv "${RUN_DIR}/logs/version_0/metrics.csv" \
  -o "${RUN_DIR}/training_loss_plot.png"

echo "Done: seed=${seed}  $(date)"
