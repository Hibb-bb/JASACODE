#!/usr/bin/env python3
"""Extract the text of a PDF (one block per page) with PyMuPDF."""
import argparse
from pathlib import Path

import fitz


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    args = p.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open(args.pdf) as doc, out.open("w", encoding="utf-8") as f:
        for i, page in enumerate(doc, start=1):
            f.write(f"\n===== page {i} =====\n")
            f.write(page.get_text())
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
