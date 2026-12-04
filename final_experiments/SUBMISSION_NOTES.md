# Final submission mapping and checklist notes

The reference documents are the final PDFs supplied on December 3, 2026:

| Document | SHA-256 |
|---|---|
| Manuscript `Transformer_Bayesian_Inference_Minor_Revision.pdf` | `034f8e269784cacd940190c41d810665c675e93ba7884255adc416d4704c3d0b` |
| Response `Transformer_Bayesian_Inference_Minor_Revision_response_letter_2.pdf` | `a3b4763f75450de9456f8dd0f4d9bd471ef071292c110ceb0e31585fac018ce1` |

The entry points cover manuscript Figures 3, 4, 14, 15 and response Figures 5–8, 11–14.
They exclude single-graph, Sachs, TV-loss ablations, nested graphs, and exploratory posterior baselines.
The reference PDFs are not part of the source export.

## Recorded results

`results/plotted_data.csv` is copied from the final response-grid data assembled on November 18, 2026.
Its SHA-256 is `66c3a3692af5a411e01189d6a3caf68c1732c79f560a003c6e6619a934deb872`.
Rows identify suite, architecture, training seed, graph, context length, and target node.
`kl_*` columns are episode means. `original` denotes CE-trained GPT-2 (12L8H);
`theory2L` denotes the CE-trained 2L1H model. Some historical TV fields are missing;
the final plots use only KL. The plotting code retains the figure layouts and axis limits.
PDF bytes can differ because of font versions, metadata, and rendering libraries.

The selected settings were checked against `runs/kl/rebuttal_2026-11-11/manifest.json`.
That local manifest and its absolute checkpoint paths are not required by the new entry points.
Fresh training reproduces the method. Exact recorded figures can be redrawn from the supplied CSV.
Retraining all 24 selected runs or the full HPO was not part of this code organization task.

## Update the artifact checklist

The old `acc_form_nocomment_bayes.docx` describes two anonymous repositories.
This package replaces only the graph-family portion. Do not claim it includes single-graph or Sachs code/data.
The availability of the old anonymous URLs has not been verified during this update.
After reviewing and pushing the branch, update its anonymous mirror or upload the source export as supplementary code.
No upload or push is performed by the reproduction commands.

Suggested Code Abstract:

> The graph-family code reproduces random-DAG, mixed-graph, and disjoint-graph experiments.
> It includes CE training, hyperparameter selection, KL evaluation, and figure generation.
> The supplied aggregate results allow the graph-family figures to be redrawn without training.
> Single-graph and Sachs experiments are supplied in a separate code package.

For this portion, select Python scripts, a documented text workflow, and selected tables/figures.
Do not select R Markdown or a single master script unless the other package actually provides them.
Separate CPU plotting time from GPU training/HPO time; the existing blanket 1–8 hour estimate is not verified here.
The form claims an MIT license, but this branch does not contain a LICENSE file. Confirm the intended license with the authors before submission.

## Manuscript differences to retain explicitly

The final paper's Table 2 is titled Single Graph Training. It must not describe the graph-family runs:
these use 50k steps, HPO, and 500 training contexts. Small-family evaluation ends at 500;
only random-DAG evaluation extends to 2000. The code documents these details without changing the supplied PDFs.
