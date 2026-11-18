#!/bin/bash
#SBATCH --account=p32626
#SBATCH --partition=short
#SBATCH --job-name=jasa-grid-reply
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/grid_reply_%j.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/grid_reply_%j.err
set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
cd "$PROJECT"
: "${GIT_COMMIT:?}"
export TMPDIR="$PROJECT/.tmp/grid-reply-$SLURM_JOB_ID"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/usr/bin/mkdir -p "$TMPDIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT
printf 'Commit: %s\nCommand: /usr/bin/timeout 1100 /gpfs/projects/p32626/JASACODE/.venv/bin/python /gpfs/projects/p32626/JASACODE/prepare_grid_reply.py\n' "$GIT_COMMIT"
/usr/bin/timeout 1100 "$PROJECT/.venv/bin/python" "$PROJECT/prepare_grid_reply.py"
