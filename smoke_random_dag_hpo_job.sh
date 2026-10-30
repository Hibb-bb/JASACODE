#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=rdag_hpo_smoke
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_rdag_hpo_smoke_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_rdag_hpo_smoke_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=b0976960890@gmail.com

# Tiny end-to-end check of train_random_dag_7node_hpo_job.sh's code path: each arch x loss
# trains 30 steps (validation every 10), evaluates, then summarize_random_dag_hpo.py runs
# in summary and selection mode on the outputs. Outputs go to .tmp/ and are removed after.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

SMOKE_ROOT="$TMPDIR/hpo"
RUN_SUFFIX="7nodes_p=0.7to1.0_ctx20"

echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"

for arch in gpt2 theory; do
  for loss in tv ce; do
    TRAIN_ARGS=(
      --arch "$arch" --loss "$loss" --batch-size 8 --num-nodes 7
      --edge-prob-min 0.7 --edge-prob-max 1.0 --context-len 20
      --train-step 30 --init-lr 1e-3 --warmup-steps 5 --min-lr 1e-6
      --val-batches 2 --val-batch-size 8 --val-every 10
      --test-size 20 --num-eval-dags 1
      --output-dir "${SMOKE_ROOT}/${arch}_${loss}_bs8_lr1e-3" --seed 1111
    )
    echo "Command: $(command -v python) ${PROJECT}/train_random_dag.py ${TRAIN_ARGS[*]}"
    python "${PROJECT}/train_random_dag.py" "${TRAIN_ARGS[@]}"
  done
done

SUMMARY_ARGS=(--hpo-root "$SMOKE_ROOT" --run-suffix "$RUN_SUFFIX" --seeds 1111 --context-len 500)
echo "Command: $(command -v python) ${PROJECT}/summarize_random_dag_hpo.py ${SUMMARY_ARGS[*]}"
python "${PROJECT}/summarize_random_dag_hpo.py" "${SUMMARY_ARGS[@]}"

for arch in gpt2 theory; do
  for loss in tv ce; do
    SELECT_ARGS=(--hpo-root "$SMOKE_ROOT" --run-suffix "$RUN_SUFFIX" --select-arch "$arch" --select-loss "$loss" --select-seed 1111)
    echo "Command: $(command -v python) ${PROJECT}/summarize_random_dag_hpo.py ${SELECT_ARGS[*]}"
    selected=$(python "${PROJECT}/summarize_random_dag_hpo.py" "${SELECT_ARGS[@]}")
    read -r lr batch <<< "$selected"
    echo "Selected ${arch}/${loss}: lr=${lr} batch=${batch}"
  done
done

echo "SMOKE OK  $(date)"
