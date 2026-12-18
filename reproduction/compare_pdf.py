#!/usr/bin/env python3
"""Compares a reference figure (the one in the repository) with the regenerated one.

Renders PDF -> PNG with macOS `sips` (same width for both), measures the fraction of
differing pixels and, if asked, writes a side-by-side image (reference | regenerated |
difference in red). PNG goes in directly.

    python reproduction/compare_pdf.py REF.pdf NEW.pdf [--side-by-side output.png] [--width 1600]

Output (one JSON line): {"size_ref", "size_new", "same_size", "frac_pixels_different", "verdict"}
verdict: "identical" (0 pixels), "near-identical" (< 0.1 %), "different".
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CHANNEL_THRESHOLD = 24  # per-channel difference (0-255) below this is anti-aliasing
NEAR = 1e-3             # < 0.1 % of the pixels


def rasterize(path: Path, width: int, folder: Path) -> Image.Image:
    if path.suffix.lower() == ".pdf":
        png = folder / f"{path.stem}_{abs(hash(str(path)))}.png"
        subprocess.run(["sips", "-s", "format", "png", "--resampleWidth", str(width), str(path), "--out", str(png)],
                       check=True, capture_output=True)
        img = Image.open(png)
    else:
        img = Image.open(path)
        if img.width != width:
            img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    background = Image.new("RGB", img.size, "white")
    background.paste(img.convert("RGBA"), mask=img.convert("RGBA").split()[-1])
    return background


def compare(ref: Path, new: Path, width: int = 1600, side: Path | None = None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        a = rasterize(ref, width, Path(tmp))
        b = rasterize(new, width, Path(tmp))
    res = {"size_ref": list(a.size), "size_new": list(b.size), "same_size": a.size == b.size}
    h = max(a.height, b.height)
    A = np.full((h, width, 3), 255, np.uint8); A[:a.height] = np.asarray(a)
    B = np.full((h, width, 3), 255, np.uint8); B[:b.height] = np.asarray(b)
    diff = (np.abs(A.astype(int) - B.astype(int)).max(axis=2) > CHANNEL_THRESHOLD)
    frac = float(diff.mean())
    res["frac_pixels_different"] = frac
    # tolerant: a pixel only counts if there is no similar pixel within 2 px in the other image
    # (separates drawing shift/anti-aliasing from a change of content)
    Ai, Bi = A.astype(np.int16), B.astype(np.int16)
    m1 = np.full(A.shape[:2], 255, np.int16); m2 = np.full(A.shape[:2], 255, np.int16)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            Bs = np.roll(np.roll(Bi, dy, 0), dx, 1); As = np.roll(np.roll(Ai, dy, 0), dx, 1)
            m1 = np.minimum(m1, np.abs(Ai - Bs).max(axis=2)); m2 = np.minimum(m2, np.abs(Bi - As).max(axis=2))
    frac_tol = float(((m1 > 3 * CHANNEL_THRESHOLD) | (m2 > 3 * CHANNEL_THRESHOLD)).mean())
    res["frac_different_tolerant"] = frac_tol
    if frac == 0:
        res["verdict"] = "identical"
    elif frac_tol < NEAR:
        res["verdict"] = "equal (shift ≤ 2 px)"
    else:
        res["verdict"] = "different"
    if side:
        D = (0.25 * A + 0.75 * 255).astype(np.uint8)          # faded reference
        D[diff] = (220, 30, 30)                               # differing pixels in red
        gap = 24
        canvas = Image.new("RGB", (3 * width + 2 * gap, h + 40), "white")
        for i, (img, label) in enumerate([(A, "APPROVED (reference)"), (B, "REGENERATED (repository)"),
                                          (D, f"DIFFERENCE: {100 * frac:.3f} % of the pixels")]):
            canvas.paste(Image.fromarray(img), (i * (width + gap), 40))
            ImageDraw.Draw(canvas).text((i * (width + gap) + 8, 10), label, fill=(0, 0, 0))
        side.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(side)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ref", type=Path); p.add_argument("new", type=Path)
    p.add_argument("--side-by-side", type=Path); p.add_argument("--width", type=int, default=1600)
    a = p.parse_args()
    print(json.dumps(compare(a.ref, a.new, a.width, a.side_by_side), ensure_ascii=False))
