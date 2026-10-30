#!/usr/bin/env python3
"""Place two existing figures (e.g. 4-panel eval plots) side by side with a heading above each."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left", required=True)
    p.add_argument("--right", required=True)
    p.add_argument("--left-title", required=True)
    p.add_argument("--right-title", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def main():
    args = parse_args()
    left, right = mpimg.imread(args.left), mpimg.imread(args.right)
    h = max(left.shape[0], right.shape[0])
    w = left.shape[1] + right.shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(w / args.dpi, h / args.dpi * 1.08), dpi=args.dpi,
                             gridspec_kw={"width_ratios": [left.shape[1], right.shape[1]]})
    for ax, img, title in zip(axes, (left, right), (args.left_title, args.right_title)):
        ax.imshow(img)
        ax.set_title(title, fontsize=11, fontweight="bold", color="#b00000")
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
