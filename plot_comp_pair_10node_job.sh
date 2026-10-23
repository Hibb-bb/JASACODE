#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=comp_pair_10n_plot
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_comp10_plot_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_comp10_plot_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Plot the complementary-pair results (output of train_comp_pair_10node_job.sh)
# in the Figure 3 layout: Transformer / Naive / Bayes.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Python: $(command -v python)"

NUM_NODES=10
OUT_DIR=runs/best/comp_pair_${NUM_NODES}nodes_ctx500
SEEDS=(1111 2222 3333)

for structure in graph_a graph_b; do
  label=${structure#graph_}
  title="Two-Graph Mixture — Graph ${label^^} (${NUM_NODES} Nodes)"
  echo "Command: $(command -v python) ${PROJECT}/plot_eval_random_dag.py --output-dir ${OUT_DIR} --run-prefix comp --run-suffix ${NUM_NODES}nodes_ctx500 --eval-type fixed --structure ${structure} --num-nodes ${NUM_NODES} --seeds ${SEEDS[*]} --title \"${title}\""
  python "${PROJECT}/plot_eval_random_dag.py" \
    --output-dir "$OUT_DIR" \
    --run-prefix comp \
    --run-suffix "${NUM_NODES}nodes_ctx500" \
    --eval-type fixed \
    --structure "$structure" \
    --num-nodes "$NUM_NODES" \
    --seeds "${SEEDS[@]}" \
    --title "$title"
done

echo "All plots done: $(date)"
