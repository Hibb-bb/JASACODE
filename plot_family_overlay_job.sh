#!/bin/bash
#SBATCH --account=p32626
#SBATCH --partition=short
#SBATCH --job-name=jasa-family-overlay
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/family_overlay_%j.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/family_overlay_%j.err
set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
cd "$PROJECT"
: "${GIT_COMMIT:?}"
: "${SLURM_JOB_ID:?}"
export TMPDIR="$PROJECT/.tmp/family-overlay-$SLURM_JOB_ID"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/mkdir -p "$TMPDIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT
printf 'Commit: %s\nCommand: /usr/bin/timeout 500 %s/.venv/bin/python %s/plot_family_overlay.py\n' "$GIT_COMMIT" "$PROJECT" "$PROJECT"
/usr/bin/timeout 500 "$PROJECT/.venv/bin/python" "$PROJECT/plot_family_overlay.py"
