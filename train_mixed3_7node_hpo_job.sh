#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_7n_hpo
#SBATCH --array=0-35%12
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_hpo_%A_%a.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_hpo_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=b0976960890@gmail.com

# Small HPO for the mixed tree/chain/general 7-node runs at 50k steps:
# layers {4, 12} x batch {16, 64} x lr {1e-4, 3e-4, 1e-3} x seeds {1111, 2222, 3333}.
# Other settings follow train_mixed3_7node_ablation_job.sh (500 examples, 256 hidden,
# 8 heads, warmup 2000, cosine to 1e-6). Validation on held-out CPTs every 1000
# steps, with ~3072 validation sequences regardless of batch size.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

LAYERS_GRID=(4 12)
BATCH_GRID=(16 64)
LR_GRID=(1e-4 3e-4 1e-3)
SEEDS=(1111 2222 3333)

idx=$SLURM_ARRAY_TASK_ID
seed=${SEEDS[$((idx % 3))]}
lr=${LR_GRID[$((idx / 3 % 3))]}
batch=${BATCH_GRID[$((idx / 9 % 2))]}
layers=${LAYERS_GRID[$((idx / 18))]}
val_batches=$((3072 / batch))

NUM_NODES=7
TRAIN_STEPS=50000
OUTPUT_DIR=runs/hpo/7_nodes_mixed3_50k/L${layers}_bs${batch}_lr${lr}
RUN_NAME=mixed_seed${seed}_ctx500_train20000
RUN_DIR=${OUTPUT_DIR}/${RUN_NAME}
CKPT=${RUN_DIR}/logs/version_0/checkpoints/best.ckpt
EVAL_DIR=${OUTPUT_DIR}/fixed_naive_eval/${RUN_NAME}_eval/fixed_structures

TRAIN_ARGS=(
  --batch-size "$batch"
  --context-len 500
  --train-step "$TRAIN_STEPS"
  --init-lr "$lr"
  --warmup-steps 2000
  --min-lr 1e-6
  --train-size 20000
  --test-size 5000
  --num-nodes "$NUM_NODES"
  --target-index 6
  --num-layers "$layers"
  --n-embd 256
  --n-head 8
  --val-batches "$val_batches"
  --val-every 1000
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
echo "Mixed tree/chain/general HPO: layers=${layers} batch=${batch} lr=${lr} seed=${seed}"
echo "Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  Node: ${SLURM_NODELIST}  Date: $(date)"
echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Command: $(command -v python) ${PROJECT}/train_mixed.py ${TRAIN_ARGS[*]}"
echo "=========================================="

python "${PROJECT}/train_mixed.py" "${TRAIN_ARGS[@]}"

echo "Command: $(command -v python) ${PROJECT}/eval_fixed_structures.py ${EVAL_ARGS[*]}"
python "${PROJECT}/eval_fixed_structures.py" "${EVAL_ARGS[@]}"

echo "Done: layers=${layers} batch=${batch} lr=${lr} seed=${seed}  $(date)"
