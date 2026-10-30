#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=pdf_to_text
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_pdf_to_text_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_pdf_to_text_%j.err
#SBATCH --time=00:15:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

# Text extraction of the revised manuscript in rebuttal_second_round/.
# Uses the mamba base Python 3.10, which has PyMuPDF in the user site-packages.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"

export TMPDIR="$PROJECT/.tmp/${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

PYTHON=/hpc/software/mamba/24.3.0/bin/python3
ARGS=(
  --pdf "${PROJECT}/rebuttal_second_round/Transformer_Bayesian_Inference (3).pdf"
  --output "${PROJECT}/tmp/paper_revision1.txt"
)

echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Command: ${PYTHON} ${PROJECT}/tools/pdf_to_text.py ${ARGS[*]}"
timeout 600 "$PYTHON" "${PROJECT}/tools/pdf_to_text.py" "${ARGS[@]}"
