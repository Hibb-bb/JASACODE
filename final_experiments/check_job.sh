#!/bin/bash
#SBATCH --job-name=jasa-final-code-check
#SBATCH --account=p32626
#SBATCH --partition=short
#SBATCH --time=00:25:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=slurm_log/final_code_check_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${GIT_COMMIT:?Supply committed revision}"
PROJECT="$PWD"
PYTHON="$PROJECT/.venv/bin/python"
export TMPDIR="$PROJECT/.tmp/final-code-$SLURM_JOB_ID"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
printf 'Commit: %s\nCommand: %s -m final_experiments.test_protocol\n' "$GIT_COMMIT" "$PYTHON"
/usr/bin/timeout 300 "$PYTHON" -m final_experiments.test_protocol
printf 'Command: %s -m final_experiments.plot --output outputs/final_figures\n' "$PYTHON"
/usr/bin/timeout 900 "$PYTHON" -m final_experiments.plot --output outputs/final_figures
