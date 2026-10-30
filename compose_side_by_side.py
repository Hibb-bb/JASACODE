#!/usr/bin/env python3
"""Place two existing figures (e.g. 4-panel eval plots) side by side with a heading above each."""
import argparse
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left", required=True)
    p.add_argument("--right", required=True)
    p.add_argument("--left-title", required=True)
    p.add_argument("--right-title", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--height", type=int, default=1200, help="Height of each figure in pixels.")
    return p.parse_args()


def load(path, height):
    img = Image.open(path).convert("RGB")
    width = round(img.width * height / img.height)
    return img.resize((width, height), Image.LANCZOS)


def main():
    args = parse_args()
    left, right = load(args.left, args.height), load(args.right, args.height)
    font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
    font = ImageFont.truetype(str(font_path), size=max(12, args.height // 32))
    gap, header = args.height // 30, args.height // 14

    canvas = Image.new("RGB", (left.width + gap + right.width, header + args.height), "white")
    canvas.paste(left, (0, header))
    canvas.paste(right, (left.width + gap, header))
    draw = ImageDraw.Draw(canvas)
    for x0, width, title in ((0, left.width, args.left_title),
                             (left.width + gap, right.width, args.right_title)):
        text_w = draw.textlength(title, font=font)
        draw.text((x0 + (width - text_w) / 2, header * 0.2), title, fill=(176, 0, 0), font=font)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
