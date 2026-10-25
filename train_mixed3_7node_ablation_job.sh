#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_7n_abl
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_abl_%A_%a.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_abl_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Ablations for the mixed tree/chain/general runs (lr 3e-4, 500 examples per
# sequence). Submit with --export=ALL,CONFIG=<name>,GIT_COMMIT=...
#   L12        12 layers, batch 16, 50k steps (the slide run's settings) with
#              per-worker data seeding (tests the data fix at 12 layers)
#   L4_noseed  4 layers, batch 64, 100k steps (train_mixed3_7node_L4_job.sh)
#              with the old shared-seed loader that repeats each batch once
#              per worker (tests the data fix at 4 layers)
#   L12_bs64   12 layers, batch 64, 100k steps (the L4 settings at 12 layers),
#              per-worker seeding, held-out validation every 1000 steps
#              (needs ~10h: submit with --time=10:00:00)

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

case "${CONFIG:-}" in
  L12)
    NUM_LAYERS=12
    BATCH_SIZE=16
    TRAIN_STEPS=50000
    OUTPUT_DIR=runs/best/7_nodes_L12_bs16_50k_ctx500_workerseed
    EXTRA_ARGS=()
    ;;
  L4_noseed)
    NUM_LAYERS=4
    BATCH_SIZE=64
    TRAIN_STEPS=100000
    OUTPUT_DIR=runs/best/7_nodes_L4_bs64_100k_ctx500_noworkerseed
    EXTRA_ARGS=(--no-worker-seed)
    ;;
  L12_bs64)
    NUM_LAYERS=12
    BATCH_SIZE=64
    TRAIN_STEPS=100000
    OUTPUT_DIR=runs/best/7_nodes_L12_bs64_100k_ctx500
    EXTRA_ARGS=(--val-batches 48 --val-every 1000)
    ;;
  *)
    echo "Unknown CONFIG '${CONFIG:-}' (expected L12, L4_noseed or L12_bs64)" >&2
    exit 1
    ;;
esac

SEEDS=(1111 2222 3333)
seed=${SEEDS[$SLURM_ARRAY_TASK_ID]}

NUM_NODES=7
RUN_NAME=mixed_seed${seed}_ctx500_train20000
RUN_DIR=${OUTPUT_DIR}/${RUN_NAME}
CKPT=${RUN_DIR}/logs/version_0/checkpoints/best.ckpt
EVAL_DIR=${OUTPUT_DIR}/fixed_naive_eval/${RUN_NAME}_eval/fixed_structures

TRAIN_ARGS=(
  --batch-size "$BATCH_SIZE"
  --context-len 500
  --train-step "$TRAIN_STEPS"
  --init-lr 3e-4
  --warmup-steps 2000
  --min-lr 1e-6
  --train-size 20000
  --test-size 5000
  --num-nodes "$NUM_NODES"
  --target-index 6
  --num-layers "$NUM_LAYERS"
  --n-embd 256
  --n-head 8
  --skip-eval
  "${EXTRA_ARGS[@]}"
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
echo "Mixed tree/chain/general ablation ${CONFIG}: ${NUM_NODES} nodes, seed=${seed}"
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

echo "Done: ${CONFIG} seed=${seed}  $(date)"
