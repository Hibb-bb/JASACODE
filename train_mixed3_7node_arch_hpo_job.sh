#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_arch_hpo
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_arch_hpo_%A_%a.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_arch_hpo_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=b0976960890@gmail.com

# Two-stage HPO for the mixed tree/chain/general 7-node runs, per model x loss.
# 500 examples, 50k steps, warmup 2000, cosine to 1e-6, OLD data loader (--no-worker-seed).
# Models: the paper codebase GPT-2 (12 layers, 8 heads, width 256, dropout 0.1, mask 0) and the
# Theorem 4.1 construction (2 layers, 1 head, width (2N+1)d = 30, mask -1).
# Losses: tv (L1 to the parent-count label) and ce (BCE on the realized value).
# Validation: 48 held-out-CPT batches of 64 every 1000 steps; checkpoint = best val/tv_true.
#
# Required env: HPO_ARCH (gpt2|theory), HPO_LOSS (tv|ce), HPO_STAGE (1|2).
# Optional env: HPO_LAYERS (e.g. 4) overrides the arch's default depth; runs then go to
#               runs/hpo/mixed3_7nodes_${HPO_ARCH}${HPO_LAYERS}L_50k instead.
# HPO_STAGE=1 (--array=0-5): batch {16, 64} x lr {1e-4, 3e-4, 1e-3}, seed 1111.
# HPO_STAGE=2 (--array=0-1): seeds {2222, 3333} with the stage-1 config of lowest minimum
#                            val/tv_true (summarize_mixed3_arch_hpo.py --select-*).

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

case "${HPO_ARCH}" in gpt2|theory) ;; *) echo "HPO_ARCH must be gpt2 or theory" >&2; exit 1 ;; esac
case "${HPO_LOSS}" in tv|ce) ;; *) echo "HPO_LOSS must be tv or ce" >&2; exit 1 ;; esac
arch=$HPO_ARCH
loss=$HPO_LOSS

BATCH_GRID=(16 64)
LR_GRID=(1e-4 3e-4 1e-3)
NUM_NODES=7
HPO_ROOT=runs/hpo/mixed3_7nodes_arch_50k
LAYER_ARGS=()
if [[ -n "${HPO_LAYERS:-}" ]]; then
  [[ "$HPO_LAYERS" =~ ^[0-9]+$ ]] || { echo "HPO_LAYERS must be a positive integer" >&2; exit 1; }
  HPO_ROOT=runs/hpo/mixed3_7nodes_${arch}${HPO_LAYERS}L_50k
  LAYER_ARGS=(--num-layers "$HPO_LAYERS")
fi
idx=$SLURM_ARRAY_TASK_ID

case "${HPO_STAGE}" in
  1)
    lr=${LR_GRID[$((idx % 3))]}
    batch=${BATCH_GRID[$((idx / 3))]}
    seed=1111
    ;;
  2)
    STAGE2_SEEDS=(2222 3333)
    seed=${STAGE2_SEEDS[$idx]}
    SELECT_ARGS=(--hpo-root "$HPO_ROOT" --select-arch "$arch" --select-loss "$loss" --select-seed 1111)
    echo "Command: $(command -v python) ${PROJECT}/summarize_mixed3_arch_hpo.py ${SELECT_ARGS[*]}"
    selected=$(python "${PROJECT}/summarize_mixed3_arch_hpo.py" "${SELECT_ARGS[@]}")
    read -r lr batch <<< "$selected"
    ;;
  *)
    echo "HPO_STAGE must be 1 or 2" >&2
    exit 1
    ;;
esac

OUTPUT_DIR=${HPO_ROOT}/${arch}_${loss}_bs${batch}_lr${lr}
RUN_NAME=mixed_seed${seed}_ctx500_train20000
CKPT=${OUTPUT_DIR}/${RUN_NAME}/logs/version_0/checkpoints/best.ckpt
EVAL_DIR=${OUTPUT_DIR}/fixed_naive_eval/${RUN_NAME}_eval/fixed_structures

TRAIN_ARGS=(
  --arch "$arch"
  "${LAYER_ARGS[@]}"
  --loss "$loss"
  --batch-size "$batch"
  --context-len 500
  --train-step 50000
  --init-lr "$lr"
  --warmup-steps 2000
  --min-lr 1e-6
  --train-size 20000
  --test-size 5000
  --num-nodes "$NUM_NODES"
  --target-index 6
  --no-worker-seed
  --val-batches 48
  --val-batch-size 64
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
echo "Mixed 3-graph HPO stage ${HPO_STAGE}: arch=${arch} layers=${HPO_LAYERS:-default} loss=${loss} batch=${batch} lr=${lr} seed=${seed}"
echo "Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  Node: ${SLURM_NODELIST}  Date: $(date)"
echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Command: $(command -v python) ${PROJECT}/train_mixed.py ${TRAIN_ARGS[*]}"
echo "=========================================="

python "${PROJECT}/train_mixed.py" "${TRAIN_ARGS[@]}"

echo "Command: $(command -v python) ${PROJECT}/eval_fixed_structures.py ${EVAL_ARGS[*]}"
python "${PROJECT}/eval_fixed_structures.py" "${EVAL_ARGS[@]}"

echo "Done: arch=${arch} loss=${loss} batch=${batch} lr=${lr} seed=${seed}  $(date)"
