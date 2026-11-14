#!/bin/bash
#SBATCH --account=p32626
#SBATCH --partition=short
#SBATCH --job-name=jasa-train-audit
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/training_audit_%j.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/training_audit_%j.err
set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
cd "$PROJECT"
: "${GIT_COMMIT:?}"
: "${SLURM_JOB_ID:?}"
export TMPDIR="$PROJECT/.tmp/training-audit-$SLURM_JOB_ID"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/mkdir -p "$TMPDIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT
printf 'Commit: %s\nCommand: /usr/bin/timeout 800 %s/.venv/bin/python %s/plot_rdag_training_audit.py\n' "$GIT_COMMIT" "$PROJECT" "$PROJECT"
/usr/bin/timeout 800 "$PROJECT/.venv/bin/python" "$PROJECT/plot_rdag_training_audit.py"
