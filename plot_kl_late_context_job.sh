#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=jasa-kl-zoom-300
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_kl_zoom_%j.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_kl_zoom_%j.err
set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
cd "$PROJECT"
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${GIT_COMMIT:?Pass committed revision}"
export TMPDIR="$PROJECT/.tmp/kl-zoom-$SLURM_JOB_ID"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
/usr/bin/mkdir -p "$TMPDIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT
printf 'Commit: %s\nCommand: /usr/bin/timeout 1700 %s/.venv/bin/python %s/plot_kl_late_context.py\n' "$GIT_COMMIT" "$PROJECT" "$PROJECT"
/usr/bin/timeout 1700 "$PROJECT/.venv/bin/python" "$PROJECT/plot_kl_late_context.py"
