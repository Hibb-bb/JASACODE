"""Print or run one training configuration; select HPO using validation TV only."""
import argparse
import csv
import json
import math
import shlex
import subprocess
import sys
from .settings import PROJECT, SUITES, SEEDS, GRID, selected, config_dir, checkpoint, run_name

def command(suite, arch, seed, root, batch, lr):
    nodes, family = SUITES[suite]
    random = suite.startswith("random")
    cmd = [sys.executable, str(PROJECT / ("train_random_dag.py" if random else "train_mixed.py")),
           "--arch", arch, "--loss", "ce", "--num-nodes", str(nodes), "--seed", str(seed),
           "--batch-size", str(batch), "--init-lr", str(lr), "--context-len", "500",
           "--train-step", "50000", "--warmup-steps", "2000", "--min-lr", "1e-6",
           "--val-batches", "48", "--val-batch-size", "64", "--val-every", "1000",
           "--test-size", "5000", "--skip-eval", "--no-progress-bar",
           "--output-dir", str(config_dir(root, suite, arch, batch, lr).resolve())]
    cmd += (["--edge-prob-min", "0.7", "--edge-prob-max", "1.0"] if random else
            ["--graph-family", family, "--train-size", "20000", "--target-index", "6", "--no-worker-seed"])
    return cmd

def select(root, suite, arch):
    candidates = []
    for batch, lr in GRID:
        ckpt = checkpoint(root, suite, arch, 1111, batch, lr)
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        with (ckpt.parents[1] / "metrics.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r.get("val/tv_true")]
        values = [float(r["val/tv_true"]) for r in rows]
        if not values or not all(map(math.isfinite, values)) or max(int(r["step"]) for r in rows) < 49999:
            raise ValueError(f"Incomplete or invalid validation: {ckpt}")
        candidates.append((min(values), batch, lr))
    score, batch, lr = min(candidates)
    return dict(suite=suite, arch=arch, batch=batch, lr=lr, validation_tv=score, selection_seed=1111)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "select"])
    p.add_argument("--suite", choices=SUITES, required=True)
    p.add_argument("--arch", choices=["theory", "gpt2"], required=True)
    p.add_argument("--root", default="runs/final_reproduction")
    p.add_argument("--seed", type=int, choices=SEEDS, default=1111)
    p.add_argument("--grid-index", type=int, choices=range(6))
    p.add_argument("--use-selection", action="store_true")
    p.add_argument("--execute", action="store_true", help="Otherwise only print the command")
    a = p.parse_args()
    if a.action == "select":
        print(json.dumps(select(a.root, a.suite, a.arch), indent=2)); return
    if a.use_selection and a.grid_index is not None:
        p.error("Choose --use-selection or --grid-index")
    batch, lr = selected(a.arch) if a.grid_index is None else GRID[a.grid_index]
    if a.use_selection:
        chosen = select(a.root, a.suite, a.arch); batch, lr = chosen["batch"], chosen["lr"]
    cmd = command(a.suite, a.arch, a.seed, a.root, batch, lr)
    print(shlex.join(cmd), flush=True)
    if a.execute:
        ckpt = checkpoint(a.root, a.suite, a.arch, a.seed, batch, lr)
        if ckpt.parents[2].exists():
            raise FileExistsError(f"Refusing to overwrite {ckpt.parents[2]}; use a fresh --root")
        subprocess.run(cmd, cwd=PROJECT, check=True, timeout=86400)

if __name__ == "__main__":
    main()
