#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_same_column_plot
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_same_column_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_same_column_%j.err
#SBATCH --time=00:10:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Per-column bar figure for the mixed tree/chain/general runs
# (input from summarize_mixed3_union_job.sh).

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

EVAL_ROOT=runs/best/7_nodes_step_50k_tvloss_new_structure_ctx500/fixed_naive_eval
echo "Command: $(command -v python) ${PROJECT}/plot_same_column_rule.py --per-node-csv ${EVAL_ROOT}/union_summary_per_node_7nodes.csv --num-nodes 7 --context-len 500 --columns 4 5 6 --output ${EVAL_ROOT}/same_column_rule_7nodes.png"
python "${PROJECT}/plot_same_column_rule.py" \
  --per-node-csv "${EVAL_ROOT}/union_summary_per_node_7nodes.csv" \
  --num-nodes 7 \
  --context-len 500 \
  --columns 4 5 6 \
  --output "${EVAL_ROOT}/same_column_rule_7nodes.png"

echo "Done: $(date)"
