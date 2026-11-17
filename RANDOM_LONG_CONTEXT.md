# Frozen random-DAG models at longer contexts

Purpose: extend the existing fixed Tree/Chain/General tests of random-DAG-trained
models from 500 to 1200 context examples. This is length generalization of frozen
checkpoints, not retraining or a new HPO search. It does not assume convergence
to Naive or to any particular rate.

Models: existing CE-trained validation-TV-selected checkpoints for 7 and 10
nodes, GPT-2 (12L8H) and theory (2L1H), seeds 1111/2222/3333: 12 tasks.
Contexts: 500 (regression check), 600, 800, 1000, 1200; 5000 episodes per
context/node/test graph. The original CPT and data seeds are preserved. Sampling
uses the original batch size 512; inference uses microbatches of 16. Both models
see the same examples for a given node count and seed. Earlier context draws
are consumed without inference to reproduce the existing 500-example results.

KL: generating CPT as reference, baseline projection to [0.01, 0.99], uniform
fallback for empty cells, no pseudo-counts. Model predictions use the existing
numerical floor 1e-6. Also retain legacy KL and TV for checks. Raw compressed CSVs
include true and predicted probabilities, conditioning counts/ones, episode/CPT
IDs and test outcomes. Completed graphs can be reused on a restart.

Compatibility: GPT-2's positional embeddings must be frozen and exactly zero.
The existing position-ID clamping is retained. If necessary, only the nonlearned
triangular attention buffer is enlarged to 1201 tokens, preserving its old
submatrix. Do not change attention backend or causal semantics. Compare logits
at 501 tokens before/after, check microbatch consistency and finite outputs at
1201 tokens, and verify the learned-parameter SHA-256 is unchanged. Theory has
no positional embeddings. All four model/node configurations undergo a GPU
smoke test before evaluation. Every evaluation also performs these checks.

At context 500, legacy KL must match saved evaluations (model atol 2e-5,
baseline atol 1e-10). Projected baseline KL must match the final rebuttal data
at atol 1e-10. Reporting waits for all tasks and checks baseline equality across
architectures. No redundant random-DAG union curve is plotted.

Output: runs/kl/rebuttal_2026-11-11/random_long_context1200/.
The separate 20-random-test-DAG evaluation is not included in this extension.
The test graphs are those in the figures motivating this request.

Extension to 1400 (November 16): export MAX_CONTEXT=1400 for the same wrapper.
Run a new compatibility smoke job, then 12 evaluation tasks, then a CPU report.
Only context 1400 receives new inference; earlier sampling draws are consumed
to preserve the RNG sequence. Existing 500–1200 predictions are left intact.
Checkpoint hashes and mask settings must match the completed 1200 runs.
Outputs and raw predictions go to random_long_context1400; reporting combines
the previous results.csv with the new 1400 rows. GPT-2's nonlearned attention
buffer is extended to 1401 with the same compatibility checks.

Extension to 1600 and 1800: export MAX_CONTEXT=1800. Both new lengths run in
each of the 12 tasks after a compatibility smoke check at 1801 tokens.
Reuse random_long_context1400 results and consume earlier RNG draws without
inference. Write new raw predictions and combined 500–1800 figures under
random_long_context1800. Checkpoint hashes and masks must match the 1400 runs.

Extension to 2000: export MAX_CONTEXT=2000. Run the compatibility check at
2001 tokens, then the 12 tasks with new inference only at context 2000.
Reuse random_long_context1800 results and verify checkpoint hashes and masks.
Preserve earlier RNG draws and write raw predictions and combined 500–2000
figures under random_long_context2000. No retraining or HPO is performed.

Execution uses eval_random_long_context_job.sh. Commit scripts first; job logs
record the commit and full executable/arguments. Submit smoke, then a dependent
run array 0-11, then a dependent CPU report (--partition=short --gres=none).
