#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=jasa-rdag10-cpu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_rdag10_hpo_cpu_%j.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_rdag10_hpo_cpu_%j.err
set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
PYTHON_EXE="$PROJECT/.venv/bin/python"
HELPER="$PROJECT/random_dag_10node_hpo.py"
cd "$PROJECT"
[[ $# -eq 1 ]] || exit 2
case "$1" in prepare|select|report) MODE=$1 ;; *) exit 2 ;; esac
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${GIT_COMMIT:?Pass committed revision}"
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ && "$GIT_COMMIT" =~ ^[0-9a-f]{40}$ ]] || exit 2
export TMPDIR="$PROJECT/.tmp/rdag10-hpo-cpu-$SLURM_JOB_ID"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/mkdir -p "$TMPDIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT
printf 'Git commit: %s\nMode: %s\n' "$GIT_COMMIT" "$MODE"
printf 'Command: %q %q %q %q %q\n' /usr/bin/timeout 6900 "$PYTHON_EXE" "$HELPER" "$MODE"
/usr/bin/timeout 6900 "$PYTHON_EXE" "$HELPER" "$MODE"
printf 'Done\n'
