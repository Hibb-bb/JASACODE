# Random-DAG rebuttal extension: ten nodes

Requested November 8, 2026. Owner: bgz1526, project p32626.

The seven-node experiments already include GPT-2 12L/8H and theory 2L/1H,
TV and realized-outcome CE, a six-setting validation-selected HPO grid, and
three seeds for each selected setting. This extension repeats that protocol
at ten nodes. It addresses the optimization-budget concern separately from
the reviewer's objective and architecture questions.

The paper's random-DAG section (Section 6.2, Figure 3 in the locally extracted
`tmp/paper_revision1.txt`) evaluates the same fixed tree/chain/general graphs
used in the fixed-structure experiments. The established four-panel plots are
retained: (a) Transformer by node, (b) Bayesian Inference by node, (c) Naive
Inference by node, (d) the node-averaged methods. Zoom plots supplement them.

## Protocol

- Train on fresh ten-node random DAGs, edge probability Uniform(0.7, 1.0),
  with the existing isolated-node repair and CPT sampler unchanged.
- GPT-2: 12 layers, 8 heads, width 256, dropout 0.1, mask 0.
- Theory construction architecture: 2 layers, 1 head, width `(2*10+1)*2 = 42`,
  no dropout or LayerNorm, mask -1. These are trained parameters, not the
  theorem's analytically chosen weights.
- TV is L1 to the existing true-parent empirical label. CE uses the realized
  target value. No silent change of labels, prior, or worker-seeding behavior.
- Context 500, 50,000 steps, AdamW; warmup 2,000, cosine minimum LR 1e-6.
- Per model/loss: batch {16,64} x LR {1e-4,3e-4,1e-3}, seed 1111.
- Fixed held-out random-DAG validation: 64 batches of 64, seed 424242,
  every 1,000 steps. Choose minimum validation TV; no test-set selection.
- Selected setting completed with seeds 1111,2222,3333: 24 grid trainings
  plus 8 extra-seed trainings. Existing ten-node paper runs lack the matching
  validation protocol and are kept as reference results, not reused for HPO.
- Test on 20 held-out random DAGs and the three fixed graphs. Each graph has
  5,000 episodes for every node at contexts 1,2,5,10,20,50,100,200,300,400,500.
  Evaluation RNG/seed offsets and batching match the seven-node pipeline.
- Checkpoints and training/validation logs are retained. New evaluations store
  mean TV and episode count per context/node. Within-DAG means, across-DAG
  averages, and mean/SD across three seeds are preserved; individual test
  predictions require reevaluation from checkpoints.
- True-parent baseline is unsmoothed MLE, labeled Bayes to match the paper.
  Naive uses all previous nodes. The union over the **random training family**
  is fully connected, so union-parent MLE equals Naive. It is not the union
  over the three fixed evaluation graphs. Undefined estimates retain TV=1.

## Execution and outputs

All new scripts must be committed before execution; jobs log the commit and
full Python executable/arguments. Use `--export=ALL,GIT_COMMIT=<commit>`.
Submit preparation CPU -> smoke GPU -> stage1 GPU array `0-23%4` -> selection
CPU -> stage2 GPU array `0-11%4` -> report CPU, all with `afterok` dependencies
and `--kill-on-invalid-dep=yes`. Four GPUs maximum for this extension.
Training has a five-hour subprocess timeout and evaluation a 150-minute
timeout within an eight-hour GPU allocation. Smoke uses a 90-minute allocation.
No mail notifications, servers, ports or recurring watchers are started.
Temporary data is project-local and removed at job exit.

Preparation verifies compact/full evaluation equivalence on ten-node fixed
and random graphs for both masks, including empty contexts and uneven batches.
It audits the completed seven-node grid, selected three-seed results and old
ten-node reference evaluation. Smoke checks all four model/loss groups,
checkpoint reload, union equality, and rendering of the actual four-panel layout.
Its retained preview is clearly marked SMOKE CHECK ONLY and is not evidence.

Output: `runs/hpo/random_dag_10nodes_dense_50k/`.

- `stage1_validation.csv`, `selection.json`, `selected_results_per_seed.csv`.
- Four validation-curve figures, including a close view of the final 10k steps.
- Sixteen full paper-layout figures: four model/loss settings x four test sets.
- Zoom/per-node comparison of selected settings and the original ten-node run.
- HPO validation grid and best-versus-original comparison.

All CE model curves use diamonds; TV curves use circles. Full curves include
small contexts, while zoom plots start at 50 examples. Fixed 50k-step HPO
does not prove convergence or inability to infer structure. Validation values
at 40k/50k and the best step are retained to inform any later training extension.
