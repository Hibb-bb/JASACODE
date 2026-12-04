"""Combine complete evaluations into the portable plotting table."""
import argparse
import json
from pathlib import Path
import pandas as pd
from .settings import SUITES, SEEDS

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    frames = []
    for suite in SUITES:
        for arch in ["theory", "gpt2"]:
            for seed in SEEDS:
                directory = a.root/suite/arch/str(seed)
                done = json.loads((directory/"complete.json").read_text())
                if done != dict(suite=suite, seed=seed, arch=arch):
                    raise ValueError(f"Wrong provenance: {directory}")
                graphs = ["lag1", "lag2", "lag3"] if suite == "disjoint7" else ["chain", "tree", "general"]
                for graph in graphs:
                    df = pd.read_csv(directory/f"eval_{graph}.csv")
                    frames.append(df.assign(suite=suite, model="theory2L" if arch=="theory" else "original",
                                            seed=seed, graph=graph))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(a.output, index=False)

if __name__ == "__main__":
    main()
