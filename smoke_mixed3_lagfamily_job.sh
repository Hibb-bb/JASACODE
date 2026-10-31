#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_lagfamily_smoke
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_lagfamily_smoke_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_lagfamily_smoke_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=b0976960890@gmail.com

# Tiny end-to-end check for the 4-layer theory HPO and the lag-family runs: 30 training steps
# each for theory 4L on tree/chain/general and theory 2L on the disjoint and nested families,
# eval_fixed_structures.py --union-parents (family read from the checkpoint), then the summary
# and plotting scripts. Outputs go to .tmp/ and are removed.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

SMOKE_ROOT="$TMPDIR/smoke"
RUN_NAME=mixed_seed1111_ctx20_train20000

echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"

for case_spec in "paper 4" "disjoint 2" "nested 2"; do
  read -r family layers <<< "$case_spec"
  case "$family" in
    paper)    structures=(tree chain general) ;;
    disjoint) structures=(lag1 lag2 lag3) ;;
    nested)   structures=(lag1 lag12 lag123) ;;
  esac
  out="${SMOKE_ROOT}/${family}/theory_tv_bs9_lr1e-3"
  eval_root="${out}/fixed_naive_eval"
  TRAIN_ARGS=(
    --graph-family "$family" --arch theory --num-layers "$layers" --loss tv
    --batch-size 9 --context-len 20 --train-step 30 --init-lr 1e-3 --warmup-steps 5 --min-lr 1e-6
    --train-size 20000 --test-size 20 --num-nodes 7 --target-index 6 --no-worker-seed
    --val-batches 2 --val-batch-size 9 --val-every 10 --skip-eval
    --output-dir "$out" --seed 1111
  )
  echo "Command: $(command -v python) ${PROJECT}/train_mixed.py ${TRAIN_ARGS[*]}"
  python "${PROJECT}/train_mixed.py" "${TRAIN_ARGS[@]}"

  EVAL_ARGS=(
    --checkpoint "${out}/${RUN_NAME}/logs/version_0/checkpoints/best.ckpt"
    --output-dir "${eval_root}/${RUN_NAME}_eval/fixed_structures"
    --num-nodes 7 --test-size 20 --context-lens 5 20 --union-parents
  )
  echo "Command: $(command -v python) ${PROJECT}/eval_fixed_structures.py ${EVAL_ARGS[*]}"
  python "${PROJECT}/eval_fixed_structures.py" "${EVAL_ARGS[@]}"

  UNION_ARGS=(--eval-root "$eval_root" --num-nodes 7 --graph-family "$family" --seeds 1111
              --run-suffix ctx20_train20000 --context-lens 5 20 --node-context-lens 20 --zoom-min 5)
  echo "Command: $(command -v python) ${PROJECT}/summarize_union_eval.py ${UNION_ARGS[*]}"
  python "${PROJECT}/summarize_union_eval.py" "${UNION_ARGS[@]}"

  for structure in "${structures[@]}"; do
    PLOT_ARGS=(--output-dir "$eval_root" --run-prefix mixed --run-suffix ctx20_train20000
               --eval-type fixed --structure "$structure" --num-nodes 7 --seeds 1111 --show-union)
    echo "Command: $(command -v python) ${PROJECT}/plot_eval_random_dag.py ${PLOT_ARGS[*]}"
    python "${PROJECT}/plot_eval_random_dag.py" "${PLOT_ARGS[@]}"
  done

  COMPARE_ARGS=(--run "theory ${layers}L" "$eval_root" --run-prefix mixed --run-suffix ctx20_train20000
                --graph-family "$family" --show-union --seeds 1111 --context-len 20 --zoom-min 5
                --output-dir "${SMOKE_ROOT}/${family}" --tag "_${family}")
  echo "Command: $(command -v python) ${PROJECT}/plot_random_dag_compare.py ${COMPARE_ARGS[*]}"
  python "${PROJECT}/plot_random_dag_compare.py" "${COMPARE_ARGS[@]}"
done

SUMMARY_ARGS=(--hpo-root "${SMOKE_ROOT}/paper" --seeds 1111 --context-len 20)
echo "Command: $(command -v python) ${PROJECT}/summarize_mixed3_arch_hpo.py ${SUMMARY_ARGS[*]}"
python "${PROJECT}/summarize_mixed3_arch_hpo.py" "${SUMMARY_ARGS[@]}"

echo "SMOKE OK  $(date)"
