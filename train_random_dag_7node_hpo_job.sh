#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=rdag_7n_hpo
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_rdag7hpo_%A_%a.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_rdag7hpo_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=b0976960890@gmail.com

# Two-stage HPO for the 7-node dense random-DAG run (edge prob 0.7-1.0, 500 examples, 50k
# steps, warmup 2000, cosine to 1e-6, old data loader), as in train_random_dag_7node_dense_job.sh.
# Models: the paper's GPT-2 (12 layers, 8 heads, width 256, dropout 0.1, mask 0, unchanged)
# and the Theorem 4.1 construction (2 layers, 1 head, width (2N+1)d = 30, mask -1).
# Losses: tv (L1 to the parent-count label, as in the paper) and ce (BCE on the realized value).
# Validation on 64 held-out random-DAG batches of 64 every 1000 steps; checkpoint = best val/tv_true.
#
# HPO_STAGE=1 (--array=0-23): arch x loss x batch {16, 64} x lr {1e-4, 3e-4, 1e-3}, seed 1111.
# HPO_STAGE=2 (--array=0-7):  arch x loss x seeds {2222, 3333} with the stage-1 config of lowest
#                             minimum val/tv_true (summarize_random_dag_hpo.py --select-*).
# Submit stage 2 with --dependency=afterany:<stage 1 job>.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

ARCH_GRID=(gpt2 theory)
LOSS_GRID=(tv ce)
BATCH_GRID=(16 64)
LR_GRID=(1e-4 3e-4 1e-3)

NUM_NODES=7
EDGE_PROB_MIN=0.7
EDGE_PROB_MAX=1.0
HPO_ROOT=runs/hpo/random_dag_7nodes_dense_50k
RUN_SUFFIX="${NUM_NODES}nodes_p=${EDGE_PROB_MIN}to${EDGE_PROB_MAX}_ctx500"
idx=$SLURM_ARRAY_TASK_ID

case "${HPO_STAGE:-1}" in
  1)
    lr=${LR_GRID[$((idx % 3))]}
    batch=${BATCH_GRID[$((idx / 3 % 2))]}
    loss=${LOSS_GRID[$((idx / 6 % 2))]}
    arch=${ARCH_GRID[$((idx / 12))]}
    seed=1111
    ;;
  2)
    STAGE2_SEEDS=(2222 3333)
    seed=${STAGE2_SEEDS[$((idx % 2))]}
    loss=${LOSS_GRID[$((idx / 2 % 2))]}
    arch=${ARCH_GRID[$((idx / 4))]}
    SELECT_ARGS=(--hpo-root "$HPO_ROOT" --run-suffix "$RUN_SUFFIX" --select-arch "$arch" --select-loss "$loss" --select-seed 1111)
    echo "Command: $(command -v python) ${PROJECT}/summarize_random_dag_hpo.py ${SELECT_ARGS[*]}"
    selected=$(python "${PROJECT}/summarize_random_dag_hpo.py" "${SELECT_ARGS[@]}")
    read -r lr batch <<< "$selected"
    ;;
  *)
    echo "Unknown HPO_STAGE=${HPO_STAGE}" >&2
    exit 1
    ;;
esac

OUTPUT_DIR=${HPO_ROOT}/${arch}_${loss}_bs${batch}_lr${lr}
RUN_DIR=${OUTPUT_DIR}/rdag_seed${seed}_${RUN_SUFFIX}

TRAIN_ARGS=(
  --arch "$arch"
  --loss "$loss"
  --batch-size "$batch"
  --num-nodes "$NUM_NODES"
  --edge-prob-min "$EDGE_PROB_MIN"
  --edge-prob-max "$EDGE_PROB_MAX"
  --context-len 500
  --train-step 50000
  --init-lr "$lr"
  --warmup-steps 2000
  --min-lr 1e-6
  --val-batches 64
  --val-batch-size 64
  --val-every 1000
  --test-size 5000
  --num-eval-dags 20
  --output-dir "$OUTPUT_DIR"
  --seed "$seed"
)

echo "=========================================="
echo "Random-DAG HPO stage ${HPO_STAGE:-1}: arch=${arch} loss=${loss} batch=${batch} lr=${lr} seed=${seed}"
echo "Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  Node: ${SLURM_NODELIST}  Date: $(date)"
echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Command: $(command -v python) ${PROJECT}/train_random_dag.py ${TRAIN_ARGS[*]}"
echo "=========================================="

python "${PROJECT}/train_random_dag.py" "${TRAIN_ARGS[@]}"

echo "Command: $(command -v python) ${PROJECT}/plot_training_loss.py --metrics_csv ${RUN_DIR}/logs/version_0/metrics.csv -o ${RUN_DIR}/training_loss_plot.png"
python "${PROJECT}/plot_training_loss.py" \
  --metrics_csv "${RUN_DIR}/logs/version_0/metrics.csv" \
  -o "${RUN_DIR}/training_loss_plot.png"

echo "Done: arch=${arch} loss=${loss} batch=${batch} lr=${lr} seed=${seed}  $(date)"
