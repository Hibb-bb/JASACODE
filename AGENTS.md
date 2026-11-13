# Evaluation data retention

Final rebuttal KL protocol (November 13, 2026): project counting baselines to
[0.01, 0.99]; leave Transformer predictions unchanged (existing numerical
epsilon 1e-6). Use CE-trained original and 2L/1H models, no 4L or CE legend
text. Match Dennis's plot_grid.py / plot_rebuttal.py style (branch
rebuttal-and-lcjepa), with full and 300–500 context figures.

Random-DAG figures must omit the union-parent baseline and its legend entry;
retain Naive, which is the same estimator in this setting. Apply to TV, KL,
smoothing, projection, full-layout and zoom figures. Keep underlying data.

User instruction, November 12, 2026: retain per-example predictions for future
metric changes. Do not keep only mean TV/KL. When producing compact summaries,
also save compressed per-example reference probabilities, model and baseline
predictions, context/node/episode identifiers, and matching sample counts when
available. Keep experiment/checkpoint/seed provenance. Reuse saved predictions
before scheduling inference. Never infer per-example probabilities from mean
metrics. Old summary-only runs need explicit recovery; code changes do not
retroactively create their prediction caches.

The binary baseline evaluator now writes *_predictions.csv.gz beside compact
CSV summaries. Incomplete sidecars retain a .partial suffix. Projection replay
jobs cache validated per-example probabilities under projection_diagnostic/
raw_predictions/<task>/ for reuse. Preserve these files during cleanup.
