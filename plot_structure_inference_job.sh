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
# Submit with --dependency=afterany:<eval array job>.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
LAG=runs/lagfamily_7nodes_50k
for family in disjoint nested; do
  ARGS=(--run "Theory 2L/1H, TV" "${LAG}/${family}/theory_tv_bs64_lr1e-3/family_bayes_eval"
        --graph-family "$family" --output "${LAG}/${family}/structure_inference_${family}.png"
        --title "Mixed ${family} family (7 Nodes): structure recovery in context")
  echo "Command: $(command -v python) ${PROJECT}/plot_structure_inference.py ${ARGS[*]}"
  python "${PROJECT}/plot_structure_inference.py" "${ARGS[@]}" || echo "plot failed for ${family}"
done

ARGS=(--run "Theory 2L/1H, TV" runs/hpo/mixed3_7nodes_arch_50k/theory_tv_bs64_lr1e-3/family_bayes_eval
      --run "Theory 4L/1H, TV" runs/hpo/mixed3_7nodes_theory4L_50k/theory_tv_bs64_lr1e-3/family_bayes_eval
      --graph-family paper --output runs/hpo/mixed3_7nodes_theory4L_50k/structure_inference_paper.png
      --title "Mixed tree/chain/general (7 Nodes): structure recovery in context")
echo "Command: $(command -v python) ${PROJECT}/plot_structure_inference.py ${ARGS[*]}"
python "${PROJECT}/plot_structure_inference.py" "${ARGS[@]}" || echo "plot failed for paper"

echo "Done  $(date)"
