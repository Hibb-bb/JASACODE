#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=eval_family_bayes
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_eval_family_bayes_%A_%a.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_eval_family_bayes_%A_%a.err
#SBATCH --time=03:30:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=b0976960890@gmail.com

# Re-evaluate trained theory-model checkpoints with the posterior-mean baselines and Bayesian
# model averaging over the training family (eval_fixed_structures.py --family-bayes).
# Same test episodes as the original evals; outputs go to {config}/family_bayes_eval/ so the
# original fixed_naive_eval/ results are kept. Runs on CPU: the baselines are numpy and the
# theory model is small.
#
# Env FAMILY_BAYES_SET: tv (default) or ce, the loss of the 2L/4L checkpoints below, or lag4L for
# the 4-layer lag-family checkpoints (TV and CE).
# --array=0-11: config = CONFIGS[idx / 3], seed = {1111, 2222, 3333}[idx % 3].

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

SET=${FAMILY_BAYES_SET:-tv}
case "$SET" in
  tv|ce)
    CONFIGS=(
      runs/lagfamily_7nodes_50k/disjoint/theory_${SET}_bs64_lr1e-3
      runs/lagfamily_7nodes_50k/nested/theory_${SET}_bs64_lr1e-3
      runs/hpo/mixed3_7nodes_arch_50k/theory_${SET}_bs64_lr1e-3
      runs/hpo/mixed3_7nodes_theory4L_50k/theory_${SET}_bs64_lr1e-3
    ) ;;
  lag4L)
    CONFIGS=(
      runs/lagfamily_7nodes_50k/disjoint/theory4L_tv_bs64_lr1e-3
      runs/lagfamily_7nodes_50k/disjoint/theory4L_ce_bs64_lr1e-3
      runs/lagfamily_7nodes_50k/nested/theory4L_tv_bs64_lr1e-3
      runs/lagfamily_7nodes_50k/nested/theory4L_ce_bs64_lr1e-3
    ) ;;
  *) echo "FAMILY_BAYES_SET must be tv, ce or lag4L" >&2; exit 1 ;;
esac
SEEDS=(1111 2222 3333)
idx=$SLURM_ARRAY_TASK_ID
config=${CONFIGS[$((idx / 3))]}
seed=${SEEDS[$((idx % 3))]}
RUN_NAME=mixed_seed${seed}_ctx500_train20000

EVAL_ARGS=(
  --checkpoint "${config}/${RUN_NAME}/logs/version_0/checkpoints/best.ckpt"
  --output-dir "${config}/family_bayes_eval/${RUN_NAME}_eval/fixed_structures"
  --num-nodes 7
  --test-size 5000
  --union-parents
  --family-bayes
)

echo "Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  Node: ${SLURM_NODELIST}  Date: $(date)"
echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Command: $(command -v python) ${PROJECT}/eval_fixed_structures.py ${EVAL_ARGS[*]}"
python "${PROJECT}/eval_fixed_structures.py" "${EVAL_ARGS[@]}"
echo "Done: ${config} seed=${seed}  $(date)"
