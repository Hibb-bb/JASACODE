#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=rdag_7n_hpo_summary
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_rdag7hpo_summary_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_rdag7hpo_summary_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Summary table for train_random_dag_7node_hpo_job.sh, plus the paper-layout figures
# (plot_eval_random_dag.py) for the selected config of each arch x loss.
# Submit with --dependency=afterany:<stage 2 job> so failed configs are still reported.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

NUM_NODES=7
HPO_ROOT=runs/hpo/random_dag_7nodes_dense_50k
RUN_SUFFIX="${NUM_NODES}nodes_p=0.7to1.0_ctx500"
SUMMARY_ARGS=(--hpo-root "$HPO_ROOT" --run-suffix "$RUN_SUFFIX" --seeds 1111 2222 3333 --context-len 500)

echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Command: $(command -v python) ${PROJECT}/summarize_random_dag_hpo.py ${SUMMARY_ARGS[*]}"
python "${PROJECT}/summarize_random_dag_hpo.py" "${SUMMARY_ARGS[@]}"

for arch in gpt2 theory; do
  for loss in tv ce; do
    SELECT_ARGS=(--hpo-root "$HPO_ROOT" --run-suffix "$RUN_SUFFIX" --select-arch "$arch" --select-loss "$loss" --select-seed 1111)
    echo "Command: $(command -v python) ${PROJECT}/summarize_random_dag_hpo.py ${SELECT_ARGS[*]}"
    if ! selected=$(python "${PROJECT}/summarize_random_dag_hpo.py" "${SELECT_ARGS[@]}"); then
      echo "No selected config for ${arch}/${loss}; skipping plots"
      continue
    fi
    read -r lr batch <<< "$selected"
    cfg_dir=${HPO_ROOT}/${arch}_${loss}_bs${batch}_lr${lr}
    PLOT_ARGS=(
      --output-dir "$cfg_dir"
      --run-prefix rdag
      --run-suffix "$RUN_SUFFIX"
      --num-nodes "$NUM_NODES"
      --seeds 1111 2222 3333
    )
    echo "Selected ${arch}/${loss}: ${cfg_dir}"
    echo "Command: $(command -v python) ${PROJECT}/plot_eval_random_dag.py ${PLOT_ARGS[*]} --eval-type random_dags"
    python "${PROJECT}/plot_eval_random_dag.py" "${PLOT_ARGS[@]}" --eval-type random_dags
    for structure in tree chain general; do
      echo "Command: $(command -v python) ${PROJECT}/plot_eval_random_dag.py ${PLOT_ARGS[*]} --eval-type fixed --structure ${structure}"
      python "${PROJECT}/plot_eval_random_dag.py" "${PLOT_ARGS[@]}" --eval-type fixed --structure "$structure"
    done
  done
done

echo "Done  $(date)"
