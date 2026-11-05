#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_lagfamily
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_lagfamily_%A_%a.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_lagfamily_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=b0976960890@gmail.com

# Structure-inference probes: mixed three-graph training on lag-chain families (7 nodes).
#   disjoint: lag1 / lag2 / lag3 chains, pairwise edge-disjoint
#   nested:   lag1 ⊂ lag12 ⊂ lag123
# Model: Theorem 4.1 construction (2 layers, 1 head, width 30, mask -1), batch 64, lr 1e-3 (the
# selected config of the tree/chain/general theory HPO for both losses, 2 and 4 layers). Loss from
# env LAG_LOSS (tv, the default, or ce); depth from env LAG_LAYERS (2, the default, or e.g. 4, which
# writes to theory4L_* config directories). Everything else as in
# train_mixed3_7node_arch_hpo_job.sh: 500 examples, 50k steps, OLD data loader (--no-worker-seed),
# checkpoint = best val/tv_true.
#
# --array=0-5: family = {disjoint, nested}[idx / 3], seed = {1111, 2222, 3333}[idx % 3].

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

FAMILIES=(disjoint nested)
SEEDS=(1111 2222 3333)
NUM_NODES=7
ARCH=theory
LOSS=${LAG_LOSS:-tv}
case "$LOSS" in tv|ce) ;; *) echo "LAG_LOSS must be tv or ce" >&2; exit 1 ;; esac
LAYERS=${LAG_LAYERS:-2}
[[ "$LAYERS" =~ ^[0-9]+$ ]] || { echo "LAG_LAYERS must be a positive integer" >&2; exit 1; }
CONFIG_PREFIX=$ARCH
[[ "$LAYERS" == 2 ]] || CONFIG_PREFIX=${ARCH}${LAYERS}L
BATCH=64
LR=1e-3
idx=$SLURM_ARRAY_TASK_ID
family=${FAMILIES[$((idx / 3))]}
seed=${SEEDS[$((idx % 3))]}

OUTPUT_DIR=runs/lagfamily_7nodes_50k/${family}/${CONFIG_PREFIX}_${LOSS}_bs${BATCH}_lr${LR}
RUN_NAME=mixed_seed${seed}_ctx500_train20000
CKPT=${OUTPUT_DIR}/${RUN_NAME}/logs/version_0/checkpoints/best.ckpt
EVAL_DIR=${OUTPUT_DIR}/fixed_naive_eval/${RUN_NAME}_eval/fixed_structures

TRAIN_ARGS=(
  --graph-family "$family"
  --arch "$ARCH"
  --num-layers "$LAYERS"
  --loss "$LOSS"
  --batch-size "$BATCH"
  --context-len 500
  --train-step 50000
  --init-lr "$LR"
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
  --graph-family "$family"
  --test-size 5000
  --union-parents
)

echo "=========================================="
echo "Lag-family mixed training: family=${family} arch=${ARCH} layers=${LAYERS} loss=${LOSS} batch=${BATCH} lr=${LR} seed=${seed}"
echo "Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  Node: ${SLURM_NODELIST}  Date: $(date)"
echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Command: $(command -v python) ${PROJECT}/train_mixed.py ${TRAIN_ARGS[*]}"
echo "=========================================="

python "${PROJECT}/train_mixed.py" "${TRAIN_ARGS[@]}"

echo "Command: $(command -v python) ${PROJECT}/eval_fixed_structures.py ${EVAL_ARGS[*]}"
python "${PROJECT}/eval_fixed_structures.py" "${EVAL_ARGS[@]}"

echo "Done: family=${family} seed=${seed}  $(date)"
