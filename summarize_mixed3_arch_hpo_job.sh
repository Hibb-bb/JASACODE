#!/bin/bash
#SBATCH --account=p32626
#SBATCH --job-name=mixed3_arch_hpo_summary
#SBATCH --nodes=1
#SBATCH --output=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_arch_hpo_summary_%j.out
#SBATCH --error=/projects/p32626/JASACODE/slurm_log/slurm_mixed3_arch_hpo_summary_%j.err
#SBATCH --time=03:00:00
#SBATCH --partition=short
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=b0976960890@gmail.com

# Summary table for train_mixed3_7node_arch_hpo_job.sh, plus, for the selected config of each
# arch x loss: the paper-layout figures, union_zoom and the same-column per-node figure.
# Submit with --dependency=afterany:<all stage 2 jobs> so failed configs are still reported.
# Optional env: HPO_LAYERS, as in train_mixed3_7node_arch_hpo_job.sh (then only the theory model
#               is summarized, from runs/hpo/mixed3_7nodes_theory${HPO_LAYERS}L_50k).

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
HPO_ROOT=runs/hpo/mixed3_7nodes_arch_50k
ARCHS=(theory gpt2)
if [[ -n "${HPO_LAYERS:-}" ]]; then
  [[ "$HPO_LAYERS" =~ ^[0-9]+$ ]] || { echo "HPO_LAYERS must be a positive integer" >&2; exit 1; }
  HPO_ROOT=runs/hpo/mixed3_7nodes_theory${HPO_LAYERS}L_50k
  ARCHS=(theory)
fi
SUMMARY_ARGS=(--hpo-root "$HPO_ROOT" --seeds "${SEEDS[@]}" --context-len 500)

echo "Git commit: ${GIT_COMMIT:-unknown (submit with --export=ALL,GIT_COMMIT=\$(git rev-parse HEAD))}"
echo "Command: $(command -v python) ${PROJECT}/summarize_mixed3_arch_hpo.py ${SUMMARY_ARGS[*]}"
python "${PROJECT}/summarize_mixed3_arch_hpo.py" "${SUMMARY_ARGS[@]}"

for arch in "${ARCHS[@]}"; do
  for loss in tv ce; do
    SELECT_ARGS=(--hpo-root "$HPO_ROOT" --select-arch "$arch" --select-loss "$loss" --select-seed 1111)
    echo "Command: $(command -v python) ${PROJECT}/summarize_mixed3_arch_hpo.py ${SELECT_ARGS[*]}"
    if ! selected=$(python "${PROJECT}/summarize_mixed3_arch_hpo.py" "${SELECT_ARGS[@]}"); then
      echo "No selected config for ${arch}/${loss}; skipping plots"
      continue
    fi
    read -r lr batch <<< "$selected"
    eval_root=${HPO_ROOT}/${arch}_${loss}_bs${batch}_lr${lr}/fixed_naive_eval
    echo "Selected ${arch}/${loss}: ${eval_root}"

    UNION_ARGS=(--eval-root "$eval_root" --num-nodes "$NUM_NODES" --seeds "${SEEDS[@]}")
    echo "Command: $(command -v python) ${PROJECT}/summarize_union_eval.py ${UNION_ARGS[*]}"
    python "${PROJECT}/summarize_union_eval.py" "${UNION_ARGS[@]}"

    RULE_ARGS=(--per-node-csv "${eval_root}/union_summary_per_node_${NUM_NODES}nodes.csv"
               --num-nodes "$NUM_NODES" --columns 4 5 6 --simple
               --output "${eval_root}/same_column_rule_${NUM_NODES}nodes_simple.png")
    echo "Command: $(command -v python) ${PROJECT}/plot_same_column_rule.py ${RULE_ARGS[*]}"
    python "${PROJECT}/plot_same_column_rule.py" "${RULE_ARGS[@]}"

    for structure in tree chain general; do
      PLOT_ARGS=(--output-dir "$eval_root" --run-prefix mixed --run-suffix ctx500_train20000
                 --eval-type fixed --structure "$structure" --num-nodes "$NUM_NODES"
                 --seeds "${SEEDS[@]}" --title "Mixed Graph — ${structure} (7 Nodes)")
      echo "Command: $(command -v python) ${PROJECT}/plot_eval_random_dag.py ${PLOT_ARGS[*]}"
      python "${PROJECT}/plot_eval_random_dag.py" "${PLOT_ARGS[@]}"
    done
  done
done

echo "Done  $(date)"
