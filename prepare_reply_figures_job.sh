#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=jasa-reply-final
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/reply_final_%A_%a.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/reply_final_%A_%a.err
set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
cd "$PROJECT"
: "${SLURM_JOB_ID:?}"
: "${GIT_COMMIT:?}"
case "${1:-}" in replay|report) ;; *) exit 2;; esac
export TMPDIR="$PROJECT/.tmp/reply-final-${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
/usr/bin/mkdir -p "$TMPDIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT
printf 'Commit: %s\nCommand: /usr/bin/timeout 14000 %s/.venv/bin/python %s/prepare_reply_figures.py %s --index %s\n' "$GIT_COMMIT" "$PROJECT" "$PROJECT" "$1" "${SLURM_ARRAY_TASK_ID:-0}"
/usr/bin/timeout 14000 "$PROJECT/.venv/bin/python" "$PROJECT/prepare_reply_figures.py" "$1" --index "${SLURM_ARRAY_TASK_ID:-0}"
