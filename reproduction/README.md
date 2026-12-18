# reproduction/

How to remake everything and check that the data are right.

| File | What it does |
|---|---|
| `test_canonical.py` | the nine invariant tests: canonical definitions, split, intensity, funding at the settlement hour, *z* with fr_t, numerical anchors. Runs in about 2 s |
| `data_audit.py` | the audit that comes before any experiment: dates, number of candles, gaps, SHA-256 of the datasets, causal *z* of the funding, intensity, split, the 15 events, leakage |
| `figure_manifest.csv` | one row per figure: path in LaTeX (`figure`), file in the repository (`file`), script, arguments, where the script writes (`output`), state, and the names in the Portuguese repository (`figure_pt`, `script_pt`) |
| `reproduce.py` | remakes the figures from the manifest, in a temporary copy of the repository |
| `compare_pdf.py` | compares two figures pixel by pixel (used by the checking notebooks of the Portuguese repository) |
| `galleries.py` | writes the figure galleries of the READMEs of `economics/`, `theory/`, `experiments/` and `model/` |

## Commands

Tests and audit:

```bash
.venv/bin/python reproduction/test_canonical.py
```

```bash
.venv/bin/python reproduction/data_audit.py
```

All the figures, in a new folder (about 7 min):

```bash
.venv/bin/python reproduction/reproduce.py --output outputs/regenerated
```

A single figure (by its LaTeX path):

```bash
.venv/bin/python reproduction/reproduce.py --only descriptive/risk_map.pdf --output outputs/map
```

Remake and copy the approved ones to `<topic>/figures/`, with the PNG previews, and then update the galleries:

```bash
.venv/bin/python reproduction/reproduce.py --output outputs/regenerated --update-figures
```

```bash
.venv/bin/python reproduction/galleries.py
```

Assemble the LaTeX figure folder (the paths that LaTeX uses, `figures/<folder>/<name>.pdf`):

```bash
.venv/bin/python reproduction/reproduce.py --overleaf outputs/overleaf/figures
```

The PNG previews are made with the macOS `sips` tool.

## Check

With the environment of `requirements.txt`, `reproduce.py` remakes the 54 figures (52 of the thesis and 2 animations) without failure, and all 54 are pixel-identical to the ones in `<topic>/figures/`. Each notebook in [`notebooks/`](../notebooks/) runs this check for its figures in its last cell.
