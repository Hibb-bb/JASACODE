#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_union_summary
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_union_summary_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_union_summary_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Number tables and zoomed plot (Transformer / Naive / Bayes / union-parents Bayes)
# for the re-evaluated tree/chain/general mixed-training runs.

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
  EVAL_ROOT=runs/best/${NUM_NODES}_nodes_step_50k_tvloss_new_structure_ctx500/fixed_naive_eval
  echo "Command: $(command -v python) ${PROJECT}/summarize_union_eval.py --eval-root ${EVAL_ROOT} --num-nodes ${NUM_NODES}"
  python "${PROJECT}/summarize_union_eval.py" \
    --eval-root "$EVAL_ROOT" \
    --num-nodes "$NUM_NODES"
done

echo "Done: $(date)"
