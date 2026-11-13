# Final rebuttal figures

Output: `runs/kl/rebuttal_2026-11-11/final_reply_clip001/`.
Style source: Dennis's `plot_grid.py` and `plot_rebuttal.py`, remote branch
`rebuttal-and-lcjepa`, commit `5109ef1`. The four panels are Transformer,
Bayesian Inference (true parents), Naive Inference, and Averaged Across Nodes.
Grids use three test graphs as rows and original / theory construction as columns.
Each suite also has individual four-panel figures and three-panel model comparisons.
Both full context and 300–500 zoom versions are exported as PNG and PDF.
Linear axes match Dennis's default. No TV-trained or 4-layer model is included.

Caption protocol: CE-trained checkpoints selected by the existing validation-TV
HPO procedure; three seeds (1111, 2222, 3333), 5000 episodes per context/node.
Error bars are sample standard deviations across seed means, not standard errors.
KL uses natural logarithms against the generating CPT probabilities. Baselines
use MLE followed by binary Section-5 projection to [0.01, 0.99] (gamma=0.02);
empty configurations use uniform predictions before projection. No pseudo-counts.
Transformer KL remains unchanged from the saved evaluation (numerical floor 1e-6).
Union is shown only for mixed/disjoint/nested; random-DAG union equals Naive.
Random-DAG panels evaluate on the fixed Tree/Chain/General test families, and
must not be described as the separate 20-random-test-DAG aggregate.

Baseline CPU replay consumes the original RNG stream and checks epsilon-1e-6
KL against existing evaluation for every context/node, then checks .01 KL
against the prior projection diagnostic at 300–500. Per-example probabilities,
counts, episode IDs, context and node IDs are cached as compressed CSVs for reuse.
Frozen Transformer summary KL can be reused because it is not transformed.
No training or GPU inference is performed. Replays and plots run as Slurm jobs.

Commands (job wrapper logs commit, full executable and arguments):
`sbatch --array=0-8 --export=ALL,GIT_COMMIT=<commit> prepare_reply_figures_job.sh replay`
`sbatch --dependency=afterok:<array-job> --export=ALL,GIT_COMMIT=<commit> prepare_reply_figures_job.sh report`
