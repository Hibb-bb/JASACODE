#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_fixed_naive_plot
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_plot_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_plot_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Plot the re-evaluated tree/chain/general mixed-training results
# (output of eval_mixed3_fixed_naive_job.sh) in the Figure 3 layout.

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

for NUM_NODES in 5 7; do
  OUT_DIR=runs/best/${NUM_NODES}_nodes_step_50k_tvloss_new_structure_ctx500/fixed_naive_eval
  for structure in tree chain general; do
    title="Mixed Graph — ${structure^} (${NUM_NODES} Nodes)"
    echo "Command: $(command -v python) ${PROJECT}/plot_eval_random_dag.py --output-dir ${OUT_DIR} --run-prefix mixed --run-suffix ctx500_train20000 --eval-type fixed --structure ${structure} --num-nodes ${NUM_NODES} --seeds 1111 2222 3333 4444 5555 --title \"${title}\""
    python "${PROJECT}/plot_eval_random_dag.py" \
      --output-dir "$OUT_DIR" \
      --run-prefix mixed \
      --run-suffix ctx500_train20000 \
      --eval-type fixed \
      --structure "$structure" \
      --num-nodes "$NUM_NODES" \
      --seeds 1111 2222 3333 4444 5555 \
      --title "$title"
  done
done

echo "All plots done: $(date)"
