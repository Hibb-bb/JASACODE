#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=jasa-final-doc-audit
#SBATCH --partition=short
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=slurm_log/final_doc_audit_%j.log
set -euo pipefail
PROJECT="${SLURM_SUBMIT_DIR}"
export TMPDIR="$PROJECT/.tmp/final-doc-$SLURM_JOB_ID"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR" "$PROJECT/.tmp/final-doc-text"
trap 'rm -rf "$TMPDIR"' EXIT
PYTHON=/hpc/software/mamba/24.3.0/bin/python3
echo "Commit: ${GIT_COMMIT:-$(/usr/bin/git rev-parse HEAD)}"
for name in Transformer_Bayesian_Inference_Minor_Revision Transformer_Bayesian_Inference_Minor_Revision_response_letter_2; do
    args=("$PROJECT/tools/pdf_to_text.py" --pdf "$PROJECT/rebuttal_second_round/final_exp_modification/$name.pdf" --output "$PROJECT/.tmp/final-doc-text/$name.txt")
    printf 'Command: %q ' "$PYTHON" "${args[@]}"; printf '\n'
    /usr/bin/timeout 240 "$PYTHON" "${args[@]}"
done
