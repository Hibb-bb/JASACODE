#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_arch_smoke
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_arch_smoke_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_arch_smoke_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=b0976960890@gmail.com

# Tiny end-to-end check of train_mixed3_7node_arch_hpo_job.sh's code path: each arch x loss
# trains 30 steps (validation every 10), runs eval_fixed_structures.py --union-parents, then
# summarize_mixed3_arch_hpo.py in summary and selection mode. Outputs go to .tmp/ and are removed.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

SMOKE_ROOT="$TMPDIR/hpo"
RUN_NAME=mixed_seed1111_ctx20_train20000

echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"

for arch in theory gpt2; do
  for loss in tv ce; do
    out="${SMOKE_ROOT}/${arch}_${loss}_bs9_lr1e-3"
    TRAIN_ARGS=(
      --arch "$arch" --loss "$loss" --batch-size 9 --context-len 20
      --train-step 30 --init-lr 1e-3 --warmup-steps 5 --min-lr 1e-6
      --train-size 20000 --test-size 20 --num-nodes 7 --target-index 6 --no-worker-seed
      --val-batches 2 --val-batch-size 9 --val-every 10 --skip-eval
      --output-dir "$out" --seed 1111
    )
    echo "Command: $(command -v python) ${PROJECT}/train_mixed.py ${TRAIN_ARGS[*]}"
    python "${PROJECT}/train_mixed.py" "${TRAIN_ARGS[@]}"
    EVAL_ARGS=(
      --checkpoint "${out}/${RUN_NAME}/logs/version_0/checkpoints/best.ckpt"
      --output-dir "${out}/fixed_naive_eval/${RUN_NAME}_eval/fixed_structures"
      --num-nodes 7 --test-size 20 --context-lens 5 20 --union-parents
    )
    echo "Command: $(command -v python) ${PROJECT}/eval_fixed_structures.py ${EVAL_ARGS[*]}"
    python "${PROJECT}/eval_fixed_structures.py" "${EVAL_ARGS[@]}"
  done
done

SUMMARY_ARGS=(--hpo-root "$SMOKE_ROOT" --seeds 1111 --context-len 20)
echo "Command: $(command -v python) ${PROJECT}/summarize_mixed3_arch_hpo.py ${SUMMARY_ARGS[*]}"
python "${PROJECT}/summarize_mixed3_arch_hpo.py" "${SUMMARY_ARGS[@]}"

for arch in theory gpt2; do
  for loss in tv ce; do
    SELECT_ARGS=(--hpo-root "$SMOKE_ROOT" --select-arch "$arch" --select-loss "$loss" --select-seed 1111 --context-len 20)
    echo "Command: $(command -v python) ${PROJECT}/summarize_mixed3_arch_hpo.py ${SELECT_ARGS[*]}"
    selected=$(python "${PROJECT}/summarize_mixed3_arch_hpo.py" "${SELECT_ARGS[@]}")
    read -r lr batch <<< "$selected"
    echo "Selected ${arch}/${loss}: lr=${lr} batch=${batch}"
  done
done

echo "SMOKE OK  $(date)"
