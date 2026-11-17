#!/bin/bash
#SBATCH --account=p32626
#SBATCH --partition=gengpu
#SBATCH --job-name=jasa-rdag-ctx1200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/rdag_long_%A_%a.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/rdag_long_%A_%a.err
set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
cd "$PROJECT"
: "${GIT_COMMIT:?}"
: "${SLURM_JOB_ID:?}"
case "${1:-}" in smoke|run|report) ;; *) exit 2;; esac
export TMPDIR="$PROJECT/.tmp/rdag-long-$SLURM_JOB_ID"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
/usr/bin/mkdir -p "$TMPDIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT
MAX_CONTEXT=${MAX_CONTEXT:-1200}
case "$MAX_CONTEXT" in 1200|1400|1800|2000) ;; *) exit 2;; esac
printf 'Commit: %s\nCommand: /usr/bin/timeout 42500 %s/.venv/bin/python %s/eval_random_long_context.py %s --index %s --max-context %s\n' "$GIT_COMMIT" "$PROJECT" "$PROJECT" "$1" "${SLURM_ARRAY_TASK_ID:-0}" "$MAX_CONTEXT"
/usr/bin/timeout 42500 "$PROJECT/.venv/bin/python" "$PROJECT/eval_random_long_context.py" "$1" --index "${SLURM_ARRAY_TASK_ID:-0}" --max-context "$MAX_CONTEXT"
