#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_7n_L4_summary
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_L4_summary_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_L4_summary_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Tables, zoomed average plot and per-node bar figure for the 4-layer mixed
# tree/chain/general runs (input from train_mixed3_7node_L4_job.sh).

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

EVAL_ROOT=runs/best/7_nodes_L4_bs64_100k_ctx500/fixed_naive_eval
SUMMARY_ARGS=(--eval-root "$EVAL_ROOT" --num-nodes 7 --seeds 1111 2222 3333)
BAR_ARGS=(
  --per-node-csv "${EVAL_ROOT}/union_summary_per_node_7nodes.csv"
  --num-nodes 7
  --context-len 500
  --columns 4 5 6
  --simple
  --output "${EVAL_ROOT}/same_column_rule_7nodes_simple.png"
)

echo "Command: $(command -v python) ${PROJECT}/summarize_union_eval.py ${SUMMARY_ARGS[*]}"
python "${PROJECT}/summarize_union_eval.py" "${SUMMARY_ARGS[@]}"

echo "Command: $(command -v python) ${PROJECT}/plot_same_column_rule.py ${BAR_ARGS[*]}"
python "${PROJECT}/plot_same_column_rule.py" "${BAR_ARGS[@]}"

echo "Done: $(date)"
