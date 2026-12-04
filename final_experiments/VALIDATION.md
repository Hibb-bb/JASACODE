# Validation on December 3, 2026

The final manuscript and response letter were read in CPU job 4767316.
The reproduction code was checked in CPU job 4769852 (code commit `a33927c`).
It generated all 12 figure PDFs and PNGs: four paper grids and eight response grids.

Four protocol tests passed from a separately extracted source ZIP at commit `9b3be3b`:

- Baseline-only projection, finite KL for zero counts, and uniform empty-cell fallback.
- Equal simulated draws and results with different inference batch sizes; retained per-example probabilities and counts.
- All eight suite/architecture training commands parse; the plotting table contains all 24 runs and context/node cells.
- Extending fixed GPT-2 attention buffers preserves learned parameters and short-context predictions.

The four paper PNGs and three response zoom PNGs (mixed7, random7, random10) are byte-identical to the existing figure-source PNGs.
The supplied CSV is unchanged. The disjoint response zoom and full response grids use the same recorded values and ranges;
minor rendering differences are possible. These checks do not establish pixel identity with pages embedded in the submitted PDFs.

Environment used for checks: Python 3.13, Torch 2.9.1, Transformers 4.57.3,
PyTorch Lightning 2.6.0, NumPy 2.4.0, pandas 2.3.3, Matplotlib 3.10.8.
No new model training or full GPU checkpoint evaluation was run for this packaging task.
The source ZIP does not include trained checkpoints or full prediction caches.
