#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=rdag_7n_dense_100k
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_rdag7dense100k_%A_%a.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_rdag7dense100k_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Same as train_random_dag_7node_dense_job.sh (the paper's 7-node dense
# random-DAG run) except 100k training steps instead of 50k.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

SEEDS=(1111 2222 3333)
seed=${SEEDS[$SLURM_ARRAY_TASK_ID]}

NUM_NODES=7
EDGE_PROB_MIN=0.7
EDGE_PROB_MAX=1.0
OUTPUT_DIR=runs/best/random_dag_${NUM_NODES}nodes_p${EDGE_PROB_MIN}to${EDGE_PROB_MAX}_ctx500_100k
RUN_DIR=${OUTPUT_DIR}/rdag_seed${seed}_${NUM_NODES}nodes_p=${EDGE_PROB_MIN}to${EDGE_PROB_MAX}_ctx500

TRAIN_ARGS=(
  --batch-size 16
  --num-nodes "$NUM_NODES"
  --edge-prob-min "$EDGE_PROB_MIN"
  --edge-prob-max "$EDGE_PROB_MAX"
  --context-len 500
  --train-step 100000
  --init-lr 3e-4
  --warmup-steps 2000
  --min-lr 1e-6
  --test-size 5000
  --num-eval-dags 20
  --output-dir "$OUTPUT_DIR"
  --seed "$seed"
)

echo "=========================================="
echo "Random DAG Training — 7 Nodes, Dense (p 0.7–1.0), 100k steps, seed=${seed}"
echo "Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  Node: ${SLURM_NODELIST}  Date: $(date)"
echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Command: $(command -v python) ${PROJECT}/train_random_dag.py ${TRAIN_ARGS[*]}"
echo "=========================================="

CUDA_LAUNCH_BLOCKING=1 python "${PROJECT}/train_random_dag.py" "${TRAIN_ARGS[@]}"

echo "Command: $(command -v python) ${PROJECT}/plot_training_loss.py --metrics_csv ${RUN_DIR}/logs/version_0/metrics.csv -o ${RUN_DIR}/training_loss_plot.png"
python "${PROJECT}/plot_training_loss.py" \
  --metrics_csv "${RUN_DIR}/logs/version_0/metrics.csv" \
  -o "${RUN_DIR}/training_loss_plot.png"

echo "Done: seed=${seed}  $(date)"
