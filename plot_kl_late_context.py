"""Plot frozen CE predictions at contexts 300--500; omit loss labels and 4L."""
import json
from pathlib import Path
from rebuttal_kl import ROOT, SEEDS, command, get_manifest


def main():
    out = ROOT / "zoom_300_500"
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in get_manifest()["models"]
              if m["label"].endswith(", CE") and "4L" not in m["label"]]
    titles = {"mixed7": "Mixed tree / chain / general (7 nodes)",
              "disjoint7": "Disjoint graphs (7 nodes)",
              "nested7": "Nested graphs (7 nodes)",
              "random7": "Random-DAG training (7 nodes)",
              "random10": "Random-DAG training (10 nodes)"}
    status = {}
    for suite, title in titles.items():
        group = sorted([m for m in models if m["suite"] == suite],
                       key=lambda m: "Theory" in m["label"])
        pending = [m["label"] for m in group if not all(
            (Path(m["destination"]) / f"{m['prefix']}_seed{s}_{m['suffix']}_eval/complete.json").exists()
            for s in SEEDS)]
        status[suite] = {"pending": pending, "training_objective": "CE"}
        if pending:
            continue
        m = group[0]
        args = ["--run-prefix", m["prefix"], "--run-suffix", m["suffix"],
                "--num-nodes", m["nodes"], "--graph-family", m["family"],
                "--seeds", *SEEDS, "--show-union", "--metric", "kl",
                "--model-marker", "D", "--zoom-min", 300, "--zoom-max", 500,
                "--output-dir", out / suite, "--tag", "_300_500",
                "--title", title + ", 300–500 examples"]
        if m["random"]:
            args += ["--union-fully-connected"]
        for model in group:
            label = ("Theory construction (2L/1H)" if "Theory" in model["label"]
                     else "Original construction")
            args += ["--run", label, model["destination"]]
        command("plot_random_dag_compare.py", args, timeout=600)
    (out / "availability.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
