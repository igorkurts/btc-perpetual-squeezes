#!/usr/bin/env python3
"""Remakes the thesis figures from the code.

Reads `reproduction/figure_manifest.csv` (one row per figure), copies the code and the data to a temporary
folder, runs each script once and collects the outputs. Does not touch the repository figures unless
--update-figures is passed.

    python reproduction/reproduce.py --verify                                # only checks scripts and inputs
    python reproduction/reproduce.py --output outputs/regenerated            # remakes all and keeps them in a new folder
    python reproduction/reproduce.py --only descriptive/risk_map.pdf --output /tmp/x    # a single figure
    python reproduction/reproduce.py --output outputs/regenerated --update-figures      # and copies to <topic>/figures/
    python reproduction/reproduce.py --overleaf /tmp/overleaf_figures        # copies the approved ones with the LaTeX paths

Manifest columns:
  figure       path the LaTeX uses (figures/<figure>)
  file         where the approved figure sits in the repository (<topic>/figures/<name>)
  script, arguments, function   how to generate it (function: runs only that function of the script)
  environment  environment variables VAR=value separated by ";" ({ROOT} = root of the temporary copy)
  output       where the script writes the figure, inside the temporary copy
  state        approved, to review or rejected; only the approved ones go to <topic>/figures/
  figure_pt, script_pt   the names in the Portuguese repository (traceability only)

With --update-figures, each PDF gets a preview in <topic>/figures/png/ (used in the GitHub READMEs).
The preview is rendered with macOS Quick Look (`qlmanage`), which keeps the PDF sharp.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reproduction" / "figure_manifest.csv"
COPY = ("common", "data", "economics", "theory", "experiments", "model")
PREVIEW_WIDTH = 1200


def read_manifest() -> list[dict]:
    with MANIFEST.open(encoding="utf-8") as f:
        return [l for l in csv.DictReader(f) if l["script"]]


def key(l: dict) -> tuple:
    return (l["script"], l["arguments"], l["function"], l["environment"])


def command(python: str, script: Path, arguments: str, function: str) -> list[str]:
    if function:  # runs only one function of the script
        code = f"import runpy; runpy.run_path({str(script)!r}, run_name='reproduce')[{function!r}]()"
        return [python, "-c", code]
    return [python, str(script), *arguments.split()]


def preview(pdf: Path) -> Path:
    """Preview PNG of the PDF, at <PDF folder>/png/<name>.png."""
    png = pdf.parent / "png" / (pdf.stem + ".png")
    png.parent.mkdir(exist_ok=True)
    # macOS Quick Look renders the PDF as vectors at the final size (sips rasterizes at 72 dpi and then enlarges, which blurs).
    # qlmanage -s sets the longer side, so it is chosen to give PREVIEW_WIDTH pixels of width.
    dims = subprocess.run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(pdf)], check=True, capture_output=True, text=True)
    w, h = (float(l.split(":")[1]) for l in dims.stdout.splitlines()[1:3])
    side = round(PREVIEW_WIDTH * max(1.0, h / w))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["qlmanage", "-t", "-s", str(side), "-o", tmp, str(pdf)], check=True, capture_output=True)
        shutil.move(str(Path(tmp) / (pdf.name + ".png")), str(png))
    return png


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    venv = ROOT / ".venv" / "bin" / "python"
    p.add_argument("--python", default=str(venv) if venv.exists() else sys.executable, help="Interpreter (default: .venv).")
    p.add_argument("--output", type=Path, help="New folder in which to keep the remade figures (with the LaTeX paths).")
    p.add_argument("--only", nargs="*", default=None, help="Remakes only these figures (figure column of the manifest).")
    p.add_argument("--update-figures", action="store_true", help="Copies the approved ones to <topic>/figures/ and makes the previews.")
    p.add_argument("--overleaf", type=Path, help="Copies the approved figures of the repository to this folder, with the LaTeX paths.")
    p.add_argument("--verify", action="store_true", help="Checks scripts and inputs without running.")
    args = p.parse_args()

    rows = read_manifest()
    if args.only:
        requested = set(args.only)
        rows = [l for l in rows if l["figure"] in requested]
        missing = requested - {l["figure"] for l in rows}
        if missing:
            raise KeyError(f"not in the manifest: {sorted(missing)}")

    if args.overleaf:
        if args.overleaf.exists():
            raise FileExistsError(args.overleaf)
        n = 0
        for l in rows:
            if l["state"] == "approved" and l["figure"].endswith(".pdf"):
                target = args.overleaf / l["figure"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / l["file"], target)
                n += 1
        print(f"{n} approved figures copied to {args.overleaf} (LaTeX paths: figures/<folder>/<name>.pdf)")
        return

    missing = sorted({l["script"] for l in rows if not (ROOT / l["script"]).is_file()})
    if missing:
        raise FileNotFoundError(missing)
    runs = list(dict.fromkeys(key(l) for l in rows))
    if args.verify:
        print(f"OK: {len(runs)} runs, {len(rows)} figures with a script in the manifest.")
        return
    if args.output and args.output.exists():
        raise FileExistsError(args.output)

    temp = Path(tempfile.mkdtemp(prefix="thesis_figures_"))
    for folder in COPY:
        shutil.copytree(ROOT / folder, temp / folder, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store", "png"))
    logs = temp / "logs"
    logs.mkdir()
    base_env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(temp / "mpl"))
    Path(base_env["MPLCONFIGDIR"]).mkdir()

    failures = []
    for i, (script_rel, arguments, function, environment) in enumerate(runs, 1):
        script = temp / script_rel
        env = dict(base_env)
        for pair in filter(None, environment.split(";")):
            k, v = pair.split("=", 1)
            env[k.strip()] = v.strip().replace("{ROOT}", str(temp))
        label = f"{i:02d}_{script.parent.name}_{script.stem}" + (f"_{arguments.split()[0].strip('-')}" if arguments else "")
        t0 = time.monotonic()
        r = subprocess.run(command(args.python, script, arguments, function), cwd=script.parent, env=env,
                           capture_output=True, text=True, timeout=1800)
        (logs / f"{label}.log").write_text(r.stdout + "\n--- STDERR ---\n" + r.stderr)
        if r.returncode:
            failures.append((script_rel, f"exit code {r.returncode}; log {logs / (label + '.log')}"))
            print(f"FAILED {label}", flush=True)
            continue
        print(f"OK {label} {time.monotonic() - t0:.1f}s", flush=True)

    dest = args.output or temp / "figures"
    dest.mkdir(parents=True)
    done = 0
    for l in rows:
        source = temp / l["output"]
        if not source.is_file():
            failures.append((l["figure"], f"output not found: {l['output']}"))
            continue
        target = dest / l["figure"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        done += 1
    print(f"{done}/{len(rows)} figures remade in {dest}; logs in {logs}")
    for f in failures:
        print("FAILURE:", *f)

    if args.update_figures:
        n = 0
        for l in rows:
            if l["state"] != "approved" or not (dest / l["figure"]).is_file():
                continue
            target = ROOT / l["file"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest / l["figure"], target)
            if target.suffix == ".pdf":
                preview(target)
            n += 1
        print(f"{n} approved figures copied to <topic>/figures/ (with previews in png/).")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
