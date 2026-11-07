#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=jasa-lag-hpo
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_lag_hpo_%A_%a.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_lag_hpo_%A_%a.err

# Stage 1: array 0-39%8, five new settings for each family x depth x loss.
# Stage 2: array 0-23%8, selected config x three seeds; existing runs are reused.
# Same 50k budget and old data loader as the original lag-family experiments.
set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
PYTHON_EXE="$PROJECT/.venv/bin/python"
HELPER="$PROJECT/lagfamily_hpo.py"
cd "$PROJECT"
[[ $# -eq 1 ]] || exit 2
case "$1" in stage1|stage2) STAGE=$1 ;; *) exit 2 ;; esac
: "${SLURM_ARRAY_TASK_ID:?Submit an array job}"
: "${SLURM_ARRAY_JOB_ID:?Submit an array job}"
: "${GIT_COMMIT:?Pass the committed revision}"
[[ "$GIT_COMMIT" =~ ^[0-9a-f]{40}$ ]] || exit 2
[[ "$SLURM_ARRAY_TASK_ID" =~ ^[0-9]+$ && "$SLURM_ARRAY_JOB_ID" =~ ^[0-9]+$ ]] || exit 2
export TMPDIR="$PROJECT/.tmp/lag-hpo-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/mkdir -p "$TMPDIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT

IDX=$SLURM_ARRAY_TASK_ID
if [[ "$STAGE" == stage1 ]]; then
  (( IDX < 40 )) || exit 2
  GROUP=$((IDX / 5))
  BATCHES=(16 16 16 64 64)
  LRS=(1e-4 3e-4 1e-3 1e-4 3e-4)
  BATCH=${BATCHES[$((IDX % 5))]}
  LR=${LRS[$((IDX % 5))]}
  SEED=1111
else
  (( IDX < 24 )) || exit 2
  GROUP=$((IDX / 3))
  SEEDS=(1111 2222 3333)
  SEED=${SEEDS[$((IDX % 3))]}
  printf 'Command: %q %q selected --group %q\n' "$PYTHON_EXE" "$HELPER" "$GROUP"
  SELECTED=$(/usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" selected --group "$GROUP")
  read -r LR BATCH <<< "$SELECTED"
  case "$LR" in 1e-4|3e-4|1e-3) ;; *) exit 2 ;; esac
  case "$BATCH" in 16|64) ;; *) exit 2 ;; esac
fi
FAMILIES=(disjoint nested)
LAYERS_GRID=(2 4)
LOSSES=(tv ce)
FAMILY=${FAMILIES[$((GROUP / 4))]}
LAYERS=${LAYERS_GRID[$(((GROUP / 2) % 2))]}
LOSS=${LOSSES[$((GROUP % 2))]}
OUTPUT="$PROJECT/runs/hpo/lagfamily_7nodes_50k/$FAMILY/theory${LAYERS}L/theory_${LOSS}_bs${BATCH}_lr${LR}"
RUN=mixed_seed${SEED}_ctx500_train20000
CHECK_ARGS=(--family "$FAMILY" --layers "$LAYERS" --loss "$LOSS" --batch "$BATCH" --lr "$LR" --seed "$SEED")
printf 'Git commit: %s\nStage: %s; family=%s layers=%s loss=%s batch=%s lr=%s seed=%s\n' \
  "$GIT_COMMIT" "$STAGE" "$FAMILY" "$LAYERS" "$LOSS" "$BATCH" "$LR" "$SEED"
printf 'Command: '
printf '%q ' /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" check "${CHECK_ARGS[@]}"
printf '\n'
if /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" check "${CHECK_ARGS[@]}"; then
  printf 'Reusing completed training\n'
else
  STATUS=$?
  [[ "$STATUS" == 3 ]] || exit "$STATUS"
  TRAIN_ARGS=(--graph-family "$FAMILY" --arch theory --num-layers "$LAYERS" --loss "$LOSS"
    --batch-size "$BATCH" --context-len 500 --train-step 50000 --init-lr "$LR"
    --warmup-steps 2000 --min-lr 1e-6 --train-size 20000 --test-size 5000 --num-nodes 7
    --target-index 6 --no-worker-seed --val-batches 48 --val-batch-size 64 --val-every 1000
    --skip-eval --no-progress-bar --output-dir "$OUTPUT" --seed "$SEED")
  printf 'Command: '
  printf '%q ' /usr/bin/timeout 7200 "$PYTHON_EXE" "$PROJECT/train_mixed.py" "${TRAIN_ARGS[@]}"
  printf '\n'
  /usr/bin/timeout 7200 "$PYTHON_EXE" "$PROJECT/train_mixed.py" "${TRAIN_ARGS[@]}"
  /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" check "${CHECK_ARGS[@]}"
fi

if [[ "$STAGE" == stage2 ]]; then
  printf 'Command: '
  printf '%q ' /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" eval-check "${CHECK_ARGS[@]}"
  printf '\n'
  if /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" eval-check "${CHECK_ARGS[@]}"; then
    printf 'Reusing completed evaluation\n'
  else
    STATUS=$?
    [[ "$STATUS" == 3 ]] || exit "$STATUS"
    EVAL_ARGS=(--checkpoint "$OUTPUT/$RUN/logs/version_0/checkpoints/best.ckpt"
      --output-dir "$OUTPUT/fixed_naive_eval/${RUN}_eval/fixed_structures"
      --num-nodes 7 --graph-family "$FAMILY" --test-size 5000 --union-parents --summary-only)
    printf 'Command: '
    printf '%q ' /usr/bin/timeout 3000 "$PYTHON_EXE" "$PROJECT/eval_fixed_structures.py" "${EVAL_ARGS[@]}"
    printf '\n'
    /usr/bin/timeout 3000 "$PYTHON_EXE" "$PROJECT/eval_fixed_structures.py" "${EVAL_ARGS[@]}"
    /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" eval-check "${CHECK_ARGS[@]}"
  fi
fi
printf 'Done\n'
