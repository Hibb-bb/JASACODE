#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_7n_hpo_summary
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_hpo_summary_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_hpo_summary_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Summary table for train_mixed3_7node_hpo_job.sh. Submit with
# --dependency=afterany:<array job> so failed (e.g. diverged) configs are still reported.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

HPO_ROOT=runs/hpo/7_nodes_mixed3_50k
SUMMARY_ARGS=(--hpo-root "$HPO_ROOT" --seeds 1111 2222 3333 --context-len 500 --train-steps 50000)

echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Command: $(command -v python) ${PROJECT}/summarize_mixed3_hpo.py ${SUMMARY_ARGS[*]}"
python "${PROJECT}/summarize_mixed3_hpo.py" "${SUMMARY_ARGS[@]}"

echo "Done  $(date)"
