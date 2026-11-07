#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=jasa-rebuttal-recap
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_rebuttal_recap_%j.out
#SBATCH --error=/gpfs/projects/p32626/JASACODE/slurm_log/slurm_rebuttal_recap_%j.err

# Replot existing evaluations for the November 6 rebuttal recap.
# Mixed three-graph: theory 2L/4L x TV/CE, selected configs, three seeds.
# Random DAG: theory 2L x TV/CE evaluated on fixed tree/chain/general graphs.
# There are no random-DAG 4L theory runs in this comparison.
# The existing disjoint/nested 2L/4L x TV/CE figures are already complete.
# Pass --random-only to update just the random-DAG figures.

set -euo pipefail
PROJECT=/gpfs/projects/p32626/JASACODE
PYTHON_EXE="$PROJECT/.venv/bin/python"
PLOT_SCRIPT="$PROJECT/plot_random_dag_compare.py"
OUTPUT_DIR="$PROJECT/runs/rebuttal_recap_2026-11-06"
cd "$PROJECT"

: "${SLURM_JOB_ID:?Submit this script with sbatch}"
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ ]] || exit 2
if [[ $# -ne 0 ]]; then
  [[ $# -eq 1 && "$1" == --random-only ]] || exit 2
fi

export TMPDIR="$PROJECT/.tmp/rebuttal-recap-$SLURM_JOB_ID"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/mkdir -p "$TMPDIR" "$OUTPUT_DIR"
trap '/usr/bin/rm -rf -- "$TMPDIR"' EXIT

: "${GIT_COMMIT:?Pass the committed revision through sbatch --export}"
[[ "$GIT_COMMIT" =~ ^[0-9a-f]{40}$ ]] || exit 2
printf 'Git commit: %s\nSlurm job: %s\n' "$GIT_COMMIT" "$SLURM_JOB_ID"

if [[ $# -eq 0 ]]; then
MIXED_ARGS=(
  --run 'Theory 2L/1H, TV' "$PROJECT/runs/hpo/mixed3_7nodes_arch_50k/theory_tv_bs64_lr1e-3/fixed_naive_eval"
  --run 'Theory 2L/1H, CE' "$PROJECT/runs/hpo/mixed3_7nodes_arch_50k/theory_ce_bs64_lr1e-3/fixed_naive_eval"
  --run 'Theory 4L/1H, TV' "$PROJECT/runs/hpo/mixed3_7nodes_theory4L_50k/theory_tv_bs64_lr1e-3/fixed_naive_eval"
  --run 'Theory 4L/1H, CE' "$PROJECT/runs/hpo/mixed3_7nodes_theory4L_50k/theory_ce_bs64_lr1e-3/fixed_naive_eval"
  --run-prefix mixed --run-suffix ctx500_train20000
  --show-union --seeds 1111 2222 3333 --num-nodes 7 --zoom-min 50
  --output-dir "$OUTPUT_DIR" --tag _mixed3_2L4L_tvce
  --title 'Mixed tree / chain / general (7 Nodes), theory 2L vs 4L, TV vs CE'
)
printf 'Command: '
printf '%q ' /usr/bin/timeout 600 "$PYTHON_EXE" "$PLOT_SCRIPT" "${MIXED_ARGS[@]}"
printf '\n'
/usr/bin/timeout 600 "$PYTHON_EXE" "$PLOT_SCRIPT" "${MIXED_ARGS[@]}"
fi

RANDOM_ARGS=(
  --run 'Theory 2L/1H, TV' "$PROJECT/runs/hpo/random_dag_7nodes_dense_50k/theory_tv_bs64_lr1e-3"
  --run 'Theory 2L/1H, CE' "$PROJECT/runs/hpo/random_dag_7nodes_dense_50k/theory_ce_bs64_lr1e-3"
  --run-prefix rdag --run-suffix 7nodes_p=0.7to1.0_ctx500
  --show-union --union-fully-connected
  --seeds 1111 2222 3333 --num-nodes 7 --zoom-min 50
  --output-dir "$OUTPUT_DIR" --tag _random_dag_theory_tvce_union_diamond
  --title 'Random DAG training (7 Nodes), fixed-graph evaluation, theory 2L: TV vs CE'
)
printf 'Command: '
printf '%q ' /usr/bin/timeout 600 "$PYTHON_EXE" "$PLOT_SCRIPT" "${RANDOM_ARGS[@]}"
printf '\n'
/usr/bin/timeout 600 "$PYTHON_EXE" "$PLOT_SCRIPT" "${RANDOM_ARGS[@]}"
printf 'Done\n'
