#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=rdag_7n_100k_plot
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_rdag7dense100k_plot_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_rdag7dense100k_plot_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# 2x2 paper-format figures (random DAGs + tree/chain/general) for
# train_random_dag_7node_dense_100k_job.sh.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

OUTPUT_DIR=runs/best/random_dag_7nodes_p0.7to1.0_ctx500_100k
COMMON_ARGS=(
  --output-dir "$OUTPUT_DIR"
  --run-prefix rdag
  --run-suffix "7nodes_p=0.7to1.0_ctx500"
  --num-nodes 7
  --seeds 1111 2222 3333
)

echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"

echo "Command: $(command -v python) ${PROJECT}/plot_eval_random_dag.py ${COMMON_ARGS[*]} --eval-type random_dags"
python "${PROJECT}/plot_eval_random_dag.py" "${COMMON_ARGS[@]}" --eval-type random_dags

for structure in tree chain general; do
  echo "Command: $(command -v python) ${PROJECT}/plot_eval_random_dag.py ${COMMON_ARGS[*]} --eval-type fixed --structure ${structure}"
  python "${PROJECT}/plot_eval_random_dag.py" "${COMMON_ARGS[@]}" --eval-type fixed --structure "$structure"
done

echo "Done  $(date)"
