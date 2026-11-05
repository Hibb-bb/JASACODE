#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_lagfamily_summary
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_lagfamily_summary_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_lagfamily_summary_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Tables and figures for train_mixed3_lagfamily_job.sh, per family (disjoint, nested):
# union_zoom + summary CSVs, the paper-layout 4-panel figure per graph, and the zoom /
# per-node figures with the union-parents Bayes baseline. Env LAG_LOSS (tv, default, or ce) picks
# the config; with ce, the zoom / per-node figures compare it with the TV config. Env LAG_LAYERS
# (e.g. 4) instead summarizes both theory{L}L configs and compares 2L/{L}L x TV/CE.
# Submit with --dependency=afterany:<training array job>.

set -eo pipefail

PROJECT=/projects/p32626/JASACODE
cd "$PROJECT"
source .venv/bin/activate

export TMPDIR="$PROJECT/.tmp/${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

NUM_NODES=7
SEEDS=(1111 2222 3333)
LOSS=${LAG_LOSS:-tv}
case "$LOSS" in tv|ce) ;; *) echo "LAG_LOSS must be tv or ce" >&2; exit 1 ;; esac
LOSS_LABEL=$(echo "$LOSS" | tr '[:lower:]' '[:upper:]')
LAYERS=${LAG_LAYERS:-2}
[[ "$LAYERS" =~ ^[0-9]+$ ]] || { echo "LAG_LAYERS must be a positive integer" >&2; exit 1; }
if [[ "$LAYERS" == 2 ]]; then
  CONFIGS=(theory_${LOSS}_bs64_lr1e-3)
else
  CONFIGS=(theory${LAYERS}L_tv_bs64_lr1e-3 theory${LAYERS}L_ce_bs64_lr1e-3)
fi
echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"

for family in disjoint nested; do
  case "$family" in
    disjoint) structures=(lag1 lag2 lag3) ;;
    nested)   structures=(lag1 lag12 lag123) ;;
  esac
  family_root=runs/lagfamily_7nodes_50k/${family}

  for config in "${CONFIGS[@]}"; do
    eval_root=${family_root}/${config}/fixed_naive_eval
    UNION_ARGS=(--eval-root "$eval_root" --num-nodes "$NUM_NODES" --graph-family "$family"
                --seeds "${SEEDS[@]}")
    echo "Command: $(command -v python) ${PROJECT}/summarize_union_eval.py ${UNION_ARGS[*]}"
    python "${PROJECT}/summarize_union_eval.py" "${UNION_ARGS[@]}" || echo "summarize_union_eval failed for ${family}/${config}"

    for structure in "${structures[@]}"; do
      PLOT_ARGS=(--output-dir "$eval_root" --run-prefix mixed --run-suffix ctx500_train20000
                 --eval-type fixed --structure "$structure" --num-nodes "$NUM_NODES"
                 --seeds "${SEEDS[@]}" --show-union
                 --title "Mixed ${family} family — ${structure} (7 Nodes)")
      echo "Command: $(command -v python) ${PROJECT}/plot_eval_random_dag.py ${PLOT_ARGS[*]}"
      python "${PROJECT}/plot_eval_random_dag.py" "${PLOT_ARGS[@]}" || echo "4-panel plot failed for ${family}/${config}/${structure}"
    done
  done

  if [[ "$LAYERS" != 2 ]]; then
    RUN_ARGS=(--run "Theory 2L/1H, TV" "${family_root}/theory_tv_bs64_lr1e-3/fixed_naive_eval"
              --run "Theory 2L/1H, CE" "${family_root}/theory_ce_bs64_lr1e-3/fixed_naive_eval"
              --run "Theory ${LAYERS}L/1H, TV" "${family_root}/theory${LAYERS}L_tv_bs64_lr1e-3/fixed_naive_eval"
              --run "Theory ${LAYERS}L/1H, CE" "${family_root}/theory${LAYERS}L_ce_bs64_lr1e-3/fixed_naive_eval")
    TAG="_${family}_2L_vs_${LAYERS}L"
  elif [[ "$LOSS" == ce ]]; then
    RUN_ARGS=(--run "Theory 2L/1H, TV (bs64, lr 1e-3)" "${family_root}/theory_tv_bs64_lr1e-3/fixed_naive_eval"
              --run "Theory 2L/1H, CE (bs64, lr 1e-3)" "${family_root}/theory_ce_bs64_lr1e-3/fixed_naive_eval")
    TAG="_${family}_tv_vs_ce"
  else
    RUN_ARGS=(--run "Theory 2L/1H, ${LOSS_LABEL} (bs64, lr 1e-3)" "${family_root}/theory_${LOSS}_bs64_lr1e-3/fixed_naive_eval")
    TAG="_${family}"
  fi
  COMPARE_ARGS=("${RUN_ARGS[@]}"
                --run-prefix mixed --run-suffix ctx500_train20000 --graph-family "$family"
                --show-union --seeds "${SEEDS[@]}" --output-dir "$family_root" --tag "$TAG"
                --title "Mixed ${family} family (7 Nodes), Theorem 4.1 construction")
  echo "Command: $(command -v python) ${PROJECT}/plot_random_dag_compare.py ${COMPARE_ARGS[*]}"
  python "${PROJECT}/plot_random_dag_compare.py" "${COMPARE_ARGS[@]}" || echo "comparison plot failed for ${family}"
done

echo "Done  $(date)"
