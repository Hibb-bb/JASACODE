#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=plot_structure_inference
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_plot_structure_inference_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_plot_structure_inference_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Structure-recovery figures from eval_family_bayes_job.sh (plot_structure_inference.py).
# Env STRUCTURE_PLOT_SET: tv (default; TV checkpoints) or tv_ce (TV and CE side by side, written
# to *_tv_vs_ce.png), or lag_2L_4L (lag families only: 2L/4L x TV/CE, written to *_2L_vs_4L.png).
# Submit with --dependency=afterany:<eval array job(s)>.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
LOSSES=(tv)
SUFFIX=""
if [[ "${STRUCTURE_PLOT_SET:-tv}" == tv_ce ]]; then
  LOSSES=(tv ce)
  SUFFIX="_tv_vs_ce"
fi

LAG=runs/lagfamily_7nodes_50k
if [[ "${STRUCTURE_PLOT_SET:-tv}" == lag_2L_4L ]]; then
  for family in disjoint nested; do
    ARGS=()
    for spec in "2L theory" "4L theory4L"; do
      read -r layers prefix <<< "$spec"
      for loss in tv ce; do
        ARGS+=(--run "Theory ${layers}/1H, ${loss^^}" "${LAG}/${family}/${prefix}_${loss}_bs64_lr1e-3/family_bayes_eval")
      done
    done
    ARGS+=(--graph-family "$family" --output "${LAG}/${family}/structure_inference_${family}_2L_vs_4L.png"
           --title "Mixed ${family} family (7 Nodes): structure recovery in context")
    echo "Command: $(command -v python) ${PROJECT}/plot_structure_inference.py ${ARGS[*]}"
    python "${PROJECT}/plot_structure_inference.py" "${ARGS[@]}" || echo "plot failed for ${family}"
  done
  echo "Done  $(date)"
  exit 0
fi

for family in disjoint nested; do
  ARGS=()
  for loss in "${LOSSES[@]}"; do
    ARGS+=(--run "Theory 2L/1H, ${loss^^}" "${LAG}/${family}/theory_${loss}_bs64_lr1e-3/family_bayes_eval")
  done
  ARGS+=(--graph-family "$family" --output "${LAG}/${family}/structure_inference_${family}${SUFFIX}.png"
         --title "Mixed ${family} family (7 Nodes): structure recovery in context")
  echo "Command: $(command -v python) ${PROJECT}/plot_structure_inference.py ${ARGS[*]}"
  python "${PROJECT}/plot_structure_inference.py" "${ARGS[@]}" || echo "plot failed for ${family}"
done

ARGS=()
for loss in "${LOSSES[@]}"; do
  ARGS+=(--run "Theory 2L/1H, ${loss^^}" "runs/hpo/mixed3_7nodes_arch_50k/theory_${loss}_bs64_lr1e-3/family_bayes_eval"
         --run "Theory 4L/1H, ${loss^^}" "runs/hpo/mixed3_7nodes_theory4L_50k/theory_${loss}_bs64_lr1e-3/family_bayes_eval")
done
ARGS+=(--graph-family paper --output "runs/hpo/mixed3_7nodes_theory4L_50k/structure_inference_paper${SUFFIX}.png"
       --title "Mixed tree/chain/general (7 Nodes): structure recovery in context")
echo "Command: $(command -v python) ${PROJECT}/plot_structure_inference.py ${ARGS[*]}"
python "${PROJECT}/plot_structure_inference.py" "${ARGS[@]}" || echo "plot failed for paper"

echo "Done  $(date)"
