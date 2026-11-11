# KL re-evaluation, November 11, 2026

Presentation update: show CE-trained models only, as requested. The authoritative
report is now ce_figures/ (43 four-panel figures, 5 zoom and 5 per-node plots;
13 configurations, 39 seed tasks). reply_figures_ce/ contains available previews
and the eventual 7/10-node one-page comparison. TV-trained predictions and old
TV/CE figures remain archived; training and HPO selection are unchanged. The
counts below describe the original full evaluation manifest, not the CE-only report.

Owner: bgz1526. This evaluates existing models; it does not train or reselect
checkpoints. HPO settings and checkpoints retain their validation-TV selection.
The KL function is ported from colleague commit 00310cf on rebuttal-and-lcjepa.
No unrelated Sachs or LC-JEPA training changes are merged.

For these synthetic experiments the reference remains the generating CPT:
KL(p_true || prediction), natural logarithms (nats). Undefined predictions use
a uniform distribution. Predictions are clipped to [1e-6, 1-1e-6] and normalized.
This is the colleague's regularized KL convention, not raw unsmoothed KL.
All methods use the same per-episode reference. Save uniform-fallback and
clipping fractions alongside each KL mean, including the union-parent baseline.
Random-family union equals Naive. Do not use the union of only fixed test graphs.

Scope: mixed/disjoint/nested 7-node families, theory 2L/4L and GPT-2 12L,
TV/CE; random-DAG 7 and 10 nodes, theory 2L and GPT-2 12L, TV/CE, plus the
original GPT-2 TV reference. Three seeds (1111,2222,3333) per configuration.
The colleague's separate Sachs figures are not part of this binary-data pipeline.

Preparation freezes a manifest of 28 configurations and 84 seed tasks, verifies
checkpoints and source CSV schemas, and tests analytic KL, zero probabilities,
empty contexts, uneven batches, both masks, and full/compact agreement.
Full prediction CSVs are streamed on CPU and converted to per-context/node
means. Compact TV-only sources are regenerated on GPU from saved checkpoints,
with the original data generation seeds, context list and batch sizes. The
regenerated TV must agree with the stored TV to absolute tolerance 2e-5.
Each task must have 5000 episodes per context/node and all expected graphs.
Only after validating every task does reporting proceed.

Output: runs/kl/rebuttal_2026-11-11. Old TV outputs stay in place. New compact
CSVs contain both tv_* and kl_* with their true meanings; filenames retain
eval_tv_ for compatibility with the existing loaders. Plot adapters operate
on copies in memory and label every KL axis in nats. CE uses diamonds.

Outputs: 94 paper-layout four-panel PNGs, 5 zoom comparisons, 5 per-node
comparisons, results_per_seed_node.csv, manifest.json, and report_complete.json.
Training/validation curves and HPO validation grids remain labeled TV: they
describe the original optimization and selection, not the new evaluation.

Execution: commit scripts first and pass GIT_COMMIT through sbatch --export.
CPU prepare -> GPU smoke -> GPU infer array; CPU convert array depends on
prepare. Report depends on successful completion of both arrays. Array sizes
come from the prepared manifest. Use afterok and kill-on-invalid-dep=yes.
GPU smoke/infer override partition=gengpu, gres=gpu:1, mem=40G, time=06:00:00.
At most four GPU and four conversion tasks concurrently. Each job logs its
commit and full executable/arguments. Temporary files and matplotlib cache
are project-local and cleaned on exit. No servers, ports, mail or watchers.
