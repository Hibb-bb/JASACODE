"""Published CE settings; no paths to the original cluster runs."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SEEDS = (1111, 2222, 3333)
GRID = [(b, lr) for b in (16, 64) for lr in (1e-4, 3e-4, 1e-3)]
SUITES = {"mixed7": (7, "paper"), "disjoint7": (7, "disjoint"),
          "random7": (7, "paper"), "random10": (10, "paper")}
CONTEXTS = [1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500]
LONG_CONTEXTS = CONTEXTS + [600, 800, 1000, 1200, 1400, 1600, 1800, 2000]

def selected(arch):
    return 64, 1e-3 if arch == "theory" else 1e-4

def config_dir(root, suite, arch, batch, lr):
    return Path(root) / suite / arch / f"bs{batch}_lr{lr:g}"

def run_name(suite, seed):
    nodes = SUITES[suite][0]
    return (f"rdag_seed{seed}_{nodes}nodes_p=0.7to1.0_ctx500" if suite.startswith("random")
            else f"mixed_seed{seed}_ctx500_train20000")

def checkpoint(root, suite, arch, seed, batch, lr):
    return config_dir(root, suite, arch, batch, lr) / run_name(suite, seed) / "logs/version_0/checkpoints/best.ckpt"
