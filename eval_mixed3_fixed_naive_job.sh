#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_fixed_naive_eval
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_eval_%A_%a.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_eval_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Re-evaluate the existing tree/chain/general mixed-training checkpoints
# (5 and 7 nodes, 5 seeds) with the paper-correct naive baseline and the
# union-of-parents Bayesian baseline. No retraining.
# Array task i -> NUM_NODES = NODE_LIST[i / 5], seed = SEEDS[i % 5].

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

NODE_LIST=(5 7)
SEEDS=(1111 2222 3333 4444 5555)
NUM_NODES=${NODE_LIST[$((SLURM_ARRAY_TASK_ID / 5))]}
seed=${SEEDS[$((SLURM_ARRAY_TASK_ID % 5))]}

RUN_ROOT=runs/best/${NUM_NODES}_nodes_step_50k_tvloss_new_structure_ctx500
RUN_NAME=mixed_seed${seed}_ctx500_train20000
CKPT=${RUN_ROOT}/${RUN_NAME}/logs/version_0/checkpoints/best.ckpt
OUT_DIR=${RUN_ROOT}/fixed_naive_eval/${RUN_NAME}_eval/fixed_structures

echo "=========================================="
echo "Mixed (tree/chain/general) re-eval: ${NUM_NODES} nodes, seed=${seed}"
echo "Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  Node: ${SLURM_NODELIST}  Date: $(date)"
echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Python: $(command -v python)"
echo "Command: $(command -v python) ${PROJECT}/eval_fixed_structures.py --checkpoint ${CKPT} --output-dir ${OUT_DIR} --num-nodes ${NUM_NODES} --test-size 5000 --union-parents"
echo "=========================================="

python "${PROJECT}/eval_fixed_structures.py" \
  --checkpoint "$CKPT" \
  --output-dir "$OUT_DIR" \
  --num-nodes "$NUM_NODES" \
  --test-size 5000 \
  --union-parents

echo "Done: ${NUM_NODES} nodes, seed=${seed}  $(date)"
