# Binary Section-5 projection sensitivity, November 12, 2026

Implementation commit: c7785a7ff064711593ce69e0c99671803e519608.
CPU array 8341164; GPU array 8341166; preview report 8341178; final report 8341201.
Output: runs/kl/rebuttal_2026-11-11/projection_diagnostic/.

Predeclared probability floors epsilon: 1e-6, .001, .005, .01, .02, .05.
For binary probabilities, these are precisely the Section-5 Euclidean projections
with gamma=2*epsilon. These are sensitivity settings, not values derived from the
corollary's parent-configuration probability lower bound. Do not select a floor
based on obtaining a desired method ranking.

Compare two policies at every floor: project counting baselines only, retaining
the transformer's original 1e-6 numerical clipping; or project every method at
the same floor. No pseudo-count smoothing is applied. Undefined counting estimates
use the existing uniform fallback. The generating CPT reference is never projected.

Scope: CE-trained original construction and 2L/1H, three seeds each, mixed7,
disjoint7, nested7, random7 and random10. Evaluate contexts 300/400/500 on the
existing three fixed test graphs per family. This is not an evaluation of the
colleague's single-graph-trained models or the 20 held-out random DAG test cases.
No new training or hyperparameter selection.

Saved per-example predictions are used where available. Compact-only sources
are replayed with the original checkpoints, graph/CPT generation seeds, all
context lengths (to preserve RNG state), and batch size 512. Model inference is
needed only at contexts >=300. Validation at epsilon=1e-6 must reproduce saved
KL to absolute tolerance 1e-10 for counting and 2e-5 for model GPU replays.
Each context/node must have 5000 episodes. Random-family union must equal Naive
under every tested floor. Analytic binary KL checks run before evaluation.

Each report plots mean +/- sample SD across three training seeds. Small-family
baselines share identical evaluation draws across seeds. The CSV comparison at
500 examples records every model, graph, floor and policy, including signed
model-minus-union and model-minus-true-parent differences; these are descriptive
differences, not significance tests or direct evidence of graph recovery.
