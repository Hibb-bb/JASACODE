#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=family_bayes_smoke
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_family_bayes_smoke_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_family_bayes_smoke_%j.err
#SBATCH --time=00:45:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=b0976960890@gmail.com

# Small check of eval_fixed_structures.py --family-bayes and plot_structure_inference.py on one
# disjoint-family checkpoint (300 episodes). Outputs go to .tmp/ and are removed.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

CONFIG=runs/lagfamily_7nodes_50k/disjoint/theory_tv_bs64_lr1e-3
RUN_NAME=mixed_seed1111_ctx500_train20000
echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"

EVAL_ARGS=(--checkpoint "${CONFIG}/${RUN_NAME}/logs/version_0/checkpoints/best.ckpt"
           --output-dir "${TMPDIR}/eval/${RUN_NAME}_eval/fixed_structures"
           --num-nodes 7 --test-size 300 --context-lens 20 100 500 --union-parents --family-bayes)
echo "Command: $(command -v python) ${PROJECT}/eval_fixed_structures.py ${EVAL_ARGS[*]}"
python "${PROJECT}/eval_fixed_structures.py" "${EVAL_ARGS[@]}"

PLOT_ARGS=(--run "Theory 2L/1H, TV" "${TMPDIR}/eval" --graph-family disjoint --seeds 1111
           --min-context 20 --zoom-min 20 --output "${TMPDIR}/structure_inference_smoke.png")
echo "Command: $(command -v python) ${PROJECT}/plot_structure_inference.py ${PLOT_ARGS[*]}"
python "${PROJECT}/plot_structure_inference.py" "${PLOT_ARGS[@]}"

echo "SMOKE OK  $(date)"
