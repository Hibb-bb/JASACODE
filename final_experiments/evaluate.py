"""Evaluate one trusted checkpoint using the final baseline-only KL projection."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from data import get_graph_family, compile_template_from_structure, init_graph_params_uniform
from utils.evaluate import EvalSpec, evaluate_tv_over_context_with_baselines
from utils.trainer import ICLLightningModule
from .settings import SUITES, SEEDS, CONTEXTS, LONG_CONTEXTS

def extend_context(model, length):
    """Extend fixed causal buffers only; preserve trained weights and attention semantics."""
    if not hasattr(model, "gpt2"):
        return
    wpe = model.gpt2.wpe.weight
    if wpe.requires_grad or torch.count_nonzero(wpe).item():
        raise ValueError("Long-context evaluation requires the original frozen zero position embeddings")
    for layer in model.gpt2.h:
        old = layer.attn.bias
        if old.shape[-1] < length:
            new = torch.tril(torch.ones(length, length, dtype=old.dtype, device=old.device))[None, None]
            if not torch.equal(old, new[:, :, :old.shape[-1], :old.shape[-1]]):
                raise ValueError("Unexpected attention buffer; refusing to change semantics")
            layer.attn.bias = new

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--suite", choices=SUITES, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--forward-batch-size", type=int, default=16)
    a = p.parse_args()
    if a.episodes < 1 or a.forward_batch_size < 1:
        p.error("Episodes and forward batch size must be positive")
    if a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {a.output}")
    lit = ICLLightningModule.load_from_checkpoint(str(a.checkpoint), map_location=a.device)
    model = lit.model.to(a.device).eval()
    hp = dict(lit.hparams)
    arch = hp.get("arch", "gpt2")
    nodes, family = SUITES[a.suite]
    theory = arch == "theory"
    for key, expected in dict(input_dim=nodes+1, n_layer=2 if theory else 12,
                              n_head=1 if theory else 8, n_embd=(2*nodes+1)*2 if theory else 256,
                              loss_type="ce").items():
        if hp.get(key) != expected:
            raise ValueError(f"Checkpoint {key}={hp.get(key)}; expected {expected}")
    random = a.suite.startswith("random")
    contexts = LONG_CONTEXTS if random else CONTEXTS
    extend_context(model, max(contexts)+1)
    structures, names = get_graph_family(family, nodes, seed=a.seed+5000 if random else 42)
    templates = [compile_template_from_structure(g) for g in structures]
    union = None if random else [np.unique(np.concatenate([t.parent_idx[j] for t in templates])) for j in range(nodes)]
    param_rng = np.random.default_rng(a.seed+2000 if random else 9999)
    a.output.mkdir(parents=True, exist_ok=True)
    with a.checkpoint.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    info = dict(suite=a.suite, arch=arch, seed=a.seed, checkpoint_sha256=sha,
                checkpoint=str(a.checkpoint.resolve()), hparams=hp, contexts=contexts,
                episodes=a.episodes, baseline_floor=.01, model_floor=1e-6,
                sampling_batch_size=512, forward_batch_size=a.forward_batch_size,
                torch_version=torch.__version__)
    (a.output/"provenance.json").write_text(json.dumps(info, indent=2, default=str))
    for i, (template, name) in enumerate(zip(templates, names)):
        params = init_graph_params_uniform(template, a.episodes, seed=int(param_rng.integers(0, 1000000)))
        spec = EvalSpec(context_lens=contexts, num_episodes=a.episodes, seed=123 if random else 123+i*1000,
                        output_csv=str(a.output/f"eval_{name}.csv"), device=a.device,
                        infer_batch_size=512, forward_batch_size=a.forward_batch_size,
                        mask_value=int(hp.get("mask_value", -1 if theory else 0)),
                        summary_only=True, include_kl=True, baseline_kl_eps=.01)
        evaluate_tv_over_context_with_baselines(model, template, params, spec, union_parent_idx=union)
    (a.output/"complete.json").write_text(json.dumps(dict(suite=a.suite, seed=a.seed, arch=arch)))

if __name__ == "__main__":
    main()
