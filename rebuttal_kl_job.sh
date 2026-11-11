#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=jasa-rebuttal-kl
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_rebuttal_kl_%A_%a.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_rebuttal_kl_%A_%a.err
set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
PYTHON_EXE="$PROJECT/.venv/bin/python"
[[ $# -eq 1 ]] || exit 2
case "$1" in prepare|convert|report) LIMIT=6900 ;; smoke|infer) LIMIT=20000 ;; *) exit 2 ;; esac
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${GIT_COMMIT:?Pass committed revision}"
JOB_KEY=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
IDX=${SLURM_ARRAY_TASK_ID:-0}
[[ "$GIT_COMMIT" =~ ^[0-9a-f]{40}$ && "$JOB_KEY" =~ ^[0-9]+$ && "$IDX" =~ ^[0-9]+$ ]] || exit 2
cd "$PROJECT"
export TMPDIR="$PROJECT/.tmp/rebuttal-kl-${JOB_KEY}-${IDX}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
/usr/bin/mkdir -p "$TMPDIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT
printf 'Git commit: %s\n' "$GIT_COMMIT"
printf 'Command: '
printf '%q ' /usr/bin/timeout "$LIMIT" "$PYTHON_EXE" "$PROJECT/rebuttal_kl.py" "$1" --index "$IDX"
printf '\n'
/usr/bin/timeout "$LIMIT" "$PYTHON_EXE" "$PROJECT/rebuttal_kl.py" "$1" --index "$IDX"
printf 'Done\n'
