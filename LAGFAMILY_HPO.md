# Disjoint and nested HPO

Owner: project p32626. Requested on November 6, 2026 for the JASA rebuttal.

## Fixed protocol

- Families: disjoint (`lag1`, `lag2`, `lag3`) and nested (`lag1`, `lag12`, `lag123`).
- Architecture: theory model, 2 or 4 layers, 1 head, width 30, mask -1.
- Loss: TV/L1 against the parent-count label, or CE against the realized outcome.
- Grid per family/depth/loss: batch 16/64, learning rate 1e-4/3e-4/1e-3.
- 50,000 steps; context 500; old data loader (`--no-worker-seed`).
- Same held-out validation as earlier runs: 48 batches of 64, every 1,000 steps.
- Stage 1 uses seed 1111. Select by minimum validation TV, never test TV.
- Stage 2 completes seeds 1111, 2222, 3333 for each selected configuration.
- At most eight simultaneous GPU jobs. No recurring polling process.

The 24 existing batch-64/lr-1e-3 runs are audited against saved hyperparameters,
validation logs, evaluation files and the original Slurm invocation. They are
linked into `runs/hpo/lagfamily_7nodes_50k/` without modifying their source files.
Stage 1 therefore needs 40 new trainings. Stage 2 has 24 tasks, at most 16 of
which train a new seed; the others reuse completed runs.

## Storage and evaluation

The project was nearly full when this search was prepared. Progress bars are
disabled, but CSV training and validation logs are retained. Stage 1 writes only
checkpoints and training/validation metrics. Test evaluation is performed only
for selected configurations.

New test evaluations use the same 5,000 episodes, 11 context lengths, all seven
nodes, seeds, inference batches and baseline calculations as the earlier runs.
`--summary-only` saves mean TV and episode count for each context/node rather
than each individual prediction. Means are accumulated with batch-size weights,
so unequal final batches are handled correctly. Error bars remain standard
deviations across three training seeds. Old per-episode CSVs are reused.

The CPU preparation job compares full and compact evaluation on all six graphs,
including empty contexts and uneven inference batches, before any GPU task runs.
Per-example predictions from new evaluations are not retained; reproducing those
would require rerunning evaluation from the saved checkpoints.

## Job chain and outputs

Submit committed scripts with `--export=ALL,GIT_COMMIT=<full commit>`:

1. `lagfamily_hpo_cpu_job.sh prepare` (CPU).
2. `train_lagfamily_hpo_job.sh stage1`, array `0-39%8`, after successful preparation.
3. `lagfamily_hpo_cpu_job.sh select`, after the entire stage-1 array succeeds.
4. `train_lagfamily_hpo_job.sh stage2`, array `0-23%8`, after selection succeeds.
5. `lagfamily_hpo_cpu_job.sh report`, after the entire stage-2 array succeeds.

Scripts log the commit and executable paths/arguments. Temporary processing files
stay under project-local `.tmp/` and each job removes its own directory on exit.
No services or ports are opened. Training uses Quest GPU nodes; preparation,
selection and plotting use named Slurm CPU jobs on Quest compute nodes.

The output root contains `reuse_manifest.json`, `stage1_validation.csv`,
`selection.json`, `selected_results_per_seed.csv`, validation curves, and the
usual zoom/per-node comparisons with CE diamonds and TV circles. Validation
tables include 40k and 50k values and the best step. A fixed-budget HPO alone is
not a convergence or impossibility proof; inspect these curves before deciding
whether to extend training.

Incomplete runs are rejected rather than silently reused. Failed dependencies
prevent selection/reporting on a partial grid. Existing output directories are
not overwritten with a second training run.
