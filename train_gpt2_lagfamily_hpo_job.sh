#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=jasa-lag-gpt2-hpo
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_lag_gpt2_hpo_%A_%a.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_lag_gpt2_hpo_%A_%a.err

# smoke: one GPU, four short training/checkpoint/evaluation checks.
# stage1: array 0-23%8, four groups x six settings, seed 1111.
# stage2: array 0-11%8, four selected settings x three seeds (seed 1111 reused).
set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
PYTHON_EXE="$PROJECT/.venv/bin/python"
HELPER="$PROJECT/gpt2_lagfamily_hpo.py"
cd "$PROJECT"
[[ $# -eq 1 ]] || exit 2
case "$1" in smoke|stage1|stage2) STAGE=$1 ;; *) exit 2 ;; esac
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${GIT_COMMIT:?Pass the committed revision}"
JOB_KEY=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
IDX=${SLURM_ARRAY_TASK_ID:-0}
[[ "$GIT_COMMIT" =~ ^[0-9a-f]{40}$ && "$JOB_KEY" =~ ^[0-9]+$ && "$IDX" =~ ^[0-9]+$ ]] || exit 2
export TMPDIR="$PROJECT/.tmp/lag-gpt2-${JOB_KEY}-${IDX}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/mkdir -p "$TMPDIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT
printf 'Git commit: %s\nStage: %s; task=%s_%s\n' "$GIT_COMMIT" "$STAGE" "$JOB_KEY" "$IDX"

if [[ "$STAGE" == smoke ]]; then
  for FAMILY in disjoint nested; do
    for LOSS in tv ce; do
      OUTPUT="$TMPDIR/smoke/$FAMILY/$LOSS"
      TRAIN_ARGS=(--graph-family "$FAMILY" --arch gpt2 --num-layers 12 --n-head 8 --n-embd 256
        --dropout 0.1 --mask-value 0 --loss "$LOSS" --batch-size 16 --context-len 500
        --train-step 20 --init-lr 1e-4 --warmup-steps 2 --min-lr 1e-6
        --train-size 20000 --test-size 100 --num-nodes 7 --target-index 6
        --no-worker-seed --val-batches 2 --val-batch-size 16 --val-every 10
        --skip-eval --no-progress-bar --output-dir "$OUTPUT" --seed 1111)
      printf 'Command: '
      printf '%q ' /usr/bin/timeout 600 "$PYTHON_EXE" "$PROJECT/train_mixed.py" "${TRAIN_ARGS[@]}"
      printf '\n'
      /usr/bin/timeout 600 "$PYTHON_EXE" "$PROJECT/train_mixed.py" "${TRAIN_ARGS[@]}"
      EVAL_ARGS=(--checkpoint "$OUTPUT/mixed_seed1111_ctx500_train20000/logs/version_0/checkpoints/best.ckpt"
        --output-dir "$OUTPUT/eval" --num-nodes 7 --graph-family "$FAMILY"
        --test-size 13 --context-lens 1 50 500 --batch-size 13 --union-parents --summary-only)
      printf 'Command: '
      printf '%q ' /usr/bin/timeout 600 "$PYTHON_EXE" "$PROJECT/eval_fixed_structures.py" "${EVAL_ARGS[@]}"
      printf '\n'
      /usr/bin/timeout 600 "$PYTHON_EXE" "$PROJECT/eval_fixed_structures.py" "${EVAL_ARGS[@]}"
    done
  done
  printf 'Command: %q %q %q %q smoke-check\n' /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER"
  /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" smoke-check
  exit 0
fi
: "${SLURM_ARRAY_TASK_ID:?Submit a training array}"
if [[ "$STAGE" == stage1 ]]; then
  (( IDX < 24 )) || exit 2
  GROUP=$((IDX / 6))
  BATCHES=(16 16 16 64 64 64)
  LRS=(1e-4 3e-4 1e-3 1e-4 3e-4 1e-3)
  BATCH=${BATCHES[$((IDX % 6))]}
  LR=${LRS[$((IDX % 6))]}
  SEED=1111
else
  (( IDX < 12 )) || exit 2
  GROUP=$((IDX / 3))
  SEEDS=(1111 2222 3333)
  SEED=${SEEDS[$((IDX % 3))]}
  printf 'Command: %q %q %q %q selected --group %q\n' /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" "$GROUP"
  SELECTED=$(/usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" selected --group "$GROUP")
  read -r LR BATCH <<< "$SELECTED"
  case "$LR" in 1e-4|3e-4|1e-3) ;; *) exit 2 ;; esac
  case "$BATCH" in 16|64) ;; *) exit 2 ;; esac
fi
FAMILIES=(disjoint nested)
LOSSES=(tv ce)
FAMILY=${FAMILIES[$((GROUP / 2))]}
LOSS=${LOSSES[$((GROUP % 2))]}
OUTPUT="$PROJECT/runs/hpo/lagfamily_gpt2_7nodes_50k/$FAMILY/gpt2_${LOSS}_bs${BATCH}_lr${LR}"
RUN=mixed_seed${SEED}_ctx500_train20000
CHECK_ARGS=(--family "$FAMILY" --loss "$LOSS" --batch "$BATCH" --lr "$LR" --seed "$SEED")
printf 'family=%s loss=%s batch=%s lr=%s seed=%s\n' "$FAMILY" "$LOSS" "$BATCH" "$LR" "$SEED"
printf 'Command: '
printf '%q ' /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" check "${CHECK_ARGS[@]}"
printf '\n'
if /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" check "${CHECK_ARGS[@]}"; then
  printf 'Reusing completed training\n'
else
  STATUS=$?
  [[ "$STATUS" == 3 ]] || exit "$STATUS"
  TRAIN_ARGS=(--graph-family "$FAMILY" --arch gpt2 --num-layers 12 --n-head 8 --n-embd 256
    --dropout 0.1 --mask-value 0 --loss "$LOSS" --batch-size "$BATCH" --context-len 500
    --train-step 50000 --init-lr "$LR" --warmup-steps 2000 --min-lr 1e-6
    --train-size 20000 --test-size 5000 --num-nodes 7 --target-index 6
    --no-worker-seed --val-batches 48 --val-batch-size 64 --val-every 1000
    --skip-eval --no-progress-bar --output-dir "$OUTPUT" --seed "$SEED")
  printf 'Command: '
  printf '%q ' /usr/bin/timeout 21600 "$PYTHON_EXE" "$PROJECT/train_mixed.py" "${TRAIN_ARGS[@]}"
  printf '\n'
  /usr/bin/timeout 21600 "$PYTHON_EXE" "$PROJECT/train_mixed.py" "${TRAIN_ARGS[@]}"
  printf 'Command: '
  printf '%q ' /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" check "${CHECK_ARGS[@]}"
  printf '\n'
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
    printf '%q ' /usr/bin/timeout 5400 "$PYTHON_EXE" "$PROJECT/eval_fixed_structures.py" "${EVAL_ARGS[@]}"
    printf '\n'
    /usr/bin/timeout 5400 "$PYTHON_EXE" "$PROJECT/eval_fixed_structures.py" "${EVAL_ARGS[@]}"
    printf 'Command: '
    printf '%q ' /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" eval-check "${CHECK_ARGS[@]}"
    printf '\n'
    /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" eval-check "${CHECK_ARGS[@]}"
  fi
fi
printf 'Done\n'
