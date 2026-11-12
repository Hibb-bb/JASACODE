# Counting-baseline sensitivity analysis

Run `check_baseline_smoothing_job.sh` through Slurm, passing the committed
revision in GIT_COMMIT. `--random-only` adds random-DAG 7/10-node comparisons;
`--plot-only` redraws validated outputs. Each job logs its executable and arguments.

Outputs are in runs/kl/rebuttal_2026-11-11/smoothing_diagnostic/<suite>/.
The three rules are unsmoothed MLE, Jeffreys alpha=beta=0.5, and Laplace
alpha=beta=1. Apply the same rule to Naive, true-parent and union-parent counting.
Model predictions are frozen CE checkpoints (original architecture and 2L/1H).
The figures omit CE labels and 4L, and show contexts 300, 400 and 500.
PNG and PDF versions exist for TV and KL under each rule.

Regenerate contexts on CPU with the original RNG seeds, graph templates, CPTs,
all preceding context lengths, and batch size 512. Validate unsmoothed TV/KL
against saved per-context/per-node metrics for both models and all three seeds
to absolute tolerance 1e-10 before saving comparisons. There is no retraining.
Mixed/disjoint/nested evaluations share test draws across model seeds; random-DAG
evaluations use different CPT draws per seed, retained in the baseline error bars.

Random-DAG comparisons here evaluate the three fixed test graphs (tree, chain,
general), matching the existing zoom figures; they are not the 20 held-out random
DAG test plots. Their training-family union is fully connected, so union equals
Naive under each smoothing rule, rather than the union of the three test graphs.

KL retains the colleague's natural-log, epsilon=1e-6 clipping convention.
Unsmoothed empty cells use TV=1 and a uniform prediction for KL; smoothing
defines the estimate directly as (count_1+alpha)/(count_total+alpha+beta).
These are sensitivity analyses alongside the original evaluation, not replacements
chosen to obtain a desired ranking. Similar prediction errors do not establish
that a transformer uses the same parent set as a counting baseline.

baseline_metrics.csv stores baseline means; kl_contributions.csv partitions
unsmoothed KL into boundary, empty, and interior predictions. complete.json
records validation discrepancies and implementation revisions.
