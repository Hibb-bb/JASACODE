#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=jasa-rdag10-hpo
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_rdag10_hpo_%A_%a.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_rdag10_hpo_%A_%a.err

# smoke: one GPU; stage1: 0-23%4; stage2: 0-11%4.
set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
PYTHON_EXE="$PROJECT/.venv/bin/python"
HELPER="$PROJECT/random_dag_10node_hpo.py"
TRAINER="$PROJECT/train_random_dag.py"
cd "$PROJECT"
[[ $# -eq 1 ]] || exit 2
case "$1" in smoke|stage1|stage2) STAGE=$1 ;; *) exit 2 ;; esac
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${GIT_COMMIT:?Pass committed revision}"
JOB_KEY=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
IDX=${SLURM_ARRAY_TASK_ID:-0}
[[ "$GIT_COMMIT" =~ ^[0-9a-f]{40}$ && "$JOB_KEY" =~ ^[0-9]+$ && "$IDX" =~ ^[0-9]+$ ]] || exit 2
export TMPDIR="$PROJECT/.tmp/rdag10-hpo-${JOB_KEY}-${IDX}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/mkdir -p "$TMPDIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT
printf 'Git commit: %s\nStage: %s; task=%s_%s\n' "$GIT_COMMIT" "$STAGE" "$JOB_KEY" "$IDX"

BASE_ARGS=(--num-nodes 10 --graph-family random --edge-prob-min 0.7 --edge-prob-max 1.0
  --context-len 500 --min-lr 1e-6 --val-seed 424242 --summary-only --union-fully-connected)
if [[ "$STAGE" == smoke ]]; then
  for ARCH in gpt2 theory; do
    for LOSS in tv ce; do
      OUTPUT="$TMPDIR/smoke/$ARCH/$LOSS"
      SMOKE_ARGS=("${BASE_ARGS[@]}" --arch "$ARCH" --loss "$LOSS" --batch-size 16
        --train-step 20 --init-lr 1e-4 --warmup-steps 2 --val-batches 2 --val-batch-size 16
        --val-every 10 --test-size 13 --num-eval-dags 2 --eval-context-lens 1 50 500
        --eval-batch-size 13 --output-dir "$OUTPUT" --seed 1111 --no-progress-bar)
      printf 'Command: '
      printf '%q ' /usr/bin/timeout 600 "$PYTHON_EXE" "$TRAINER" "${SMOKE_ARGS[@]}" --skip-eval
      printf '\n'
      /usr/bin/timeout 600 "$PYTHON_EXE" "$TRAINER" "${SMOKE_ARGS[@]}" --skip-eval
      CHECKPOINT="$OUTPUT/rdag_seed1111_10nodes_p=0.7to1.0_ctx500/logs/version_0/checkpoints/best.ckpt"
      printf 'Command: '
      printf '%q ' /usr/bin/timeout 600 "$PYTHON_EXE" "$TRAINER" "${SMOKE_ARGS[@]}" --eval-checkpoint "$CHECKPOINT"
      printf '\n'
      /usr/bin/timeout 600 "$PYTHON_EXE" "$TRAINER" "${SMOKE_ARGS[@]}" --eval-checkpoint "$CHECKPOINT"
    done
  done
  printf 'Command: %q %q %q %q smoke-check\n' /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER"
  /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" smoke-check
  # Render an actual smoke evaluation to exercise the paper layout on ten nodes.
  PLOT_ARGS=(--output-dir "$TMPDIR/smoke/theory/ce" --run-prefix rdag
    --run-suffix 10nodes_p=0.7to1.0_ctx500 --num-nodes 10 --seeds 1111
    --eval-type fixed --structure chain --show-union --union-fully-connected --model-marker D
    --title 'SMOKE CHECK ONLY: theory 2L/1H CE, 10 nodes')
  printf 'Command: '
  printf '%q ' /usr/bin/timeout 180 "$PYTHON_EXE" "$PROJECT/plot_eval_random_dag.py" "${PLOT_ARGS[@]}"
  printf '\n'
  /usr/bin/timeout 180 "$PYTHON_EXE" "$PROJECT/plot_eval_random_dag.py" "${PLOT_ARGS[@]}"
  /usr/bin/mkdir -p "$PROJECT/runs/hpo/random_dag_10nodes_dense_50k/smoke_validation"
  /usr/bin/cp -- "$TMPDIR/smoke/theory/ce/final_eval_fixed_chain.png" \
    "$PROJECT/runs/hpo/random_dag_10nodes_dense_50k/smoke_validation/theory_ce_four_panel.png"
  exit 0
fi
: "${SLURM_ARRAY_TASK_ID:?Submit an array}"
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
ARCHS=(gpt2 theory)
LOSSES=(tv ce)
ARCH=${ARCHS[$((GROUP / 2))]}
LOSS=${LOSSES[$((GROUP % 2))]}
OUTPUT="$PROJECT/runs/hpo/random_dag_10nodes_dense_50k/${ARCH}_${LOSS}_bs${BATCH}_lr${LR}"
RUN=rdag_seed${SEED}_10nodes_p=0.7to1.0_ctx500
CHECK_ARGS=(--arch "$ARCH" --loss "$LOSS" --batch "$BATCH" --lr "$LR" --seed "$SEED")
TRAIN_ARGS=("${BASE_ARGS[@]}" --arch "$ARCH" --loss "$LOSS" --batch-size "$BATCH"
  --train-step 50000 --init-lr "$LR" --warmup-steps 2000 --val-batches 64 --val-batch-size 64
  --val-every 1000 --test-size 5000 --num-eval-dags 20 --output-dir "$OUTPUT" --seed "$SEED"
  --no-progress-bar)
printf 'arch=%s loss=%s batch=%s lr=%s seed=%s\n' "$ARCH" "$LOSS" "$BATCH" "$LR" "$SEED"
printf 'Command: '
printf '%q ' /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" check "${CHECK_ARGS[@]}"
printf '\n'
if /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" check "${CHECK_ARGS[@]}"; then
  printf 'Reusing completed training\n'
else
  STATUS=$?
  [[ "$STATUS" == 3 ]] || exit "$STATUS"
  printf 'Command: '
  printf '%q ' /usr/bin/timeout 18000 "$PYTHON_EXE" "$TRAINER" "${TRAIN_ARGS[@]}" --skip-eval
  printf '\n'
  /usr/bin/timeout 18000 "$PYTHON_EXE" "$TRAINER" "${TRAIN_ARGS[@]}" --skip-eval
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
    CHECKPOINT="$OUTPUT/$RUN/logs/version_0/checkpoints/best.ckpt"
    printf 'Command: '
    printf '%q ' /usr/bin/timeout 9000 "$PYTHON_EXE" "$TRAINER" "${TRAIN_ARGS[@]}" --eval-checkpoint "$CHECKPOINT"
    printf '\n'
    /usr/bin/timeout 9000 "$PYTHON_EXE" "$TRAINER" "${TRAIN_ARGS[@]}" --eval-checkpoint "$CHECKPOINT"
    printf 'Command: '
    printf '%q ' /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" eval-check "${CHECK_ARGS[@]}"
    printf '\n'
    /usr/bin/timeout 60 "$PYTHON_EXE" "$HELPER" eval-check "${CHECK_ARGS[@]}"
  fi
fi
printf 'Done\n'
