#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_7n_L4
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_L4_%A_%a.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_L4_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Mixed tree/chain/general training (7 nodes) with the single-graph model and
# optimizer settings from main's single-structure.sh (4 layers, 256 hidden,
# 8 heads, batch 64, lr 3e-4, 100k steps), at 500 examples per sequence.
# Then re-evaluate with the paper naive baseline and the union-parents baseline.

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

NUM_NODES=7
OUTPUT_DIR=runs/best/7_nodes_L4_bs64_100k_ctx500
RUN_NAME=mixed_seed${seed}_ctx500_train20000
RUN_DIR=${OUTPUT_DIR}/${RUN_NAME}
CKPT=${RUN_DIR}/logs/version_0/checkpoints/best.ckpt
EVAL_DIR=${OUTPUT_DIR}/fixed_naive_eval/${RUN_NAME}_eval/fixed_structures

TRAIN_ARGS=(
  --batch-size 64
  --context-len 500
  --train-step 100000
  --init-lr 3e-4
  --warmup-steps 2000
  --min-lr 1e-6
  --train-size 20000
  --test-size 5000
  --num-nodes "$NUM_NODES"
  --target-index 6
  --num-layers 4
  --n-embd 256
  --n-head 8
  --skip-eval
  --output-dir "$OUTPUT_DIR"
  --seed "$seed"
)
EVAL_ARGS=(
  --checkpoint "$CKPT"
  --output-dir "$EVAL_DIR"
  --num-nodes "$NUM_NODES"
  --test-size 5000
  --union-parents
)

echo "=========================================="
echo "Mixed tree/chain/general, 4 layers: ${NUM_NODES} nodes, seed=${seed}"
echo "Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  Node: ${SLURM_NODELIST}  Date: $(date)"
echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Python: $(command -v python)"
echo "Command: $(command -v python) ${PROJECT}/train_mixed.py ${TRAIN_ARGS[*]}"
echo "=========================================="

python "${PROJECT}/train_mixed.py" "${TRAIN_ARGS[@]}"

echo "Command: $(command -v python) ${PROJECT}/eval_fixed_structures.py ${EVAL_ARGS[*]}"
python "${PROJECT}/eval_fixed_structures.py" "${EVAL_ARGS[@]}"

echo "Command: $(command -v python) ${PROJECT}/plot_training_loss.py --metrics_csv ${RUN_DIR}/logs/version_0/metrics.csv -o ${RUN_DIR}/training_loss_plot.png"
python "${PROJECT}/plot_training_loss.py" \
  --metrics_csv "${RUN_DIR}/logs/version_0/metrics.csv" \
  -o "${RUN_DIR}/training_loss_plot.png"

echo "Done: seed=${seed}  $(date)"
