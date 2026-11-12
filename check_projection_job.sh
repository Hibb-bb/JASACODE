#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=jasa-projection
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_projection_%A_%a.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_projection_%A_%a.err
set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
cd "$PROJECT"
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${GIT_COMMIT:?Pass committed revision}"
case "${1:-}" in run|report|inventory) ;; *) exit 2;; esac
export TMPDIR="$PROJECT/.tmp/projection-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-0}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
/usr/bin/mkdir -p "$TMPDIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT
printf 'Commit: %s\nCommand: /usr/bin/timeout 6900 %s/.venv/bin/python %s/check_projection.py %s --index %s\n' "$GIT_COMMIT" "$PROJECT" "$PROJECT" "$1" "${SLURM_ARRAY_TASK_ID:-0}"
/usr/bin/timeout 6900 "$PROJECT/.venv/bin/python" "$PROJECT/check_projection.py" "$1" --index "${SLURM_ARRAY_TASK_ID:-0}"
