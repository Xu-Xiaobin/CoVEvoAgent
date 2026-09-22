# Manuscript figures

This directory draws the paper's five main figures and one supplementary figure
from **frozen per-panel tables**. It needs no GPU, no model weights and no
licensed data — only the files in `data/`.

## Contents

| Path | What it is |
|---|---|
| `make_fig1.py` … `make_fig5.py`, `make_figS11.py` | One script per figure. Each asserts its own inputs cell by cell. |
| `figstyle.py` | Shared journal style (170 mm column width, Liberation Sans, colour-blind-safe palette), plus the `overlap check` and `tick check` self-tests each figure runs. |
| `data/v3_panels/` | **The authoritative per-panel tables** (21 CSVs) plus the regenerator `build_panels.py`. Every CSV opens with `#` comment lines recording its source artifact, the JSON key or column it was read from, and the convention in force — so any single cell can be traced back by hand. |
| `data/v4_panels/` | The older v4.0-spec panel set. `make_fig1.py` still reads `fig1f_trust_audit.csv` from here. |
| `data/v3_extra/`, `data/v4_extra/` | The **five** upstream result JSONs the drawing scripts actually read (toolset A/B, decision ledger, G40 serum arm, alarm calibration, serology distance controls). Only the consumed files are included. |
| `data/map/`, `data/*.json`, `data/*.tsv` | Other frozen inputs the scripts read (cartography coordinates, Procrustes fit, serology correlations, forecasting tables, case-count curves). |
| `fonts/` | Liberation Sans (Arial-equivalent), SIL Open Font License. |

## Run

```bash
cd manuscript/figures
python make_fig1.py     # writes Fig1.png (300 dpi) and Fig1.pdf next to the script
# ... and likewise for make_fig2 … make_fig5, make_figS11
```

Each script prints `overlap check` and `tick check` results and a few
`tidy_ticks: dropped N tick(s)` notes, which are the style layer suppressing
ticks that fall outside their axes. Both checks pass for all six figures.

**Reproducibility, stated precisely.** The plotted content is deterministic: two
consecutive runs of the same script produce PDFs that differ in **exactly one
byte**, the embedded `/CreationDate` timestamp. After normalising that field the
files are byte-identical, and they are byte-identical to the frozen v3 originals
these scripts were derived from.

So the PDFs are *not* byte-for-byte reproducible as files — matplotlib stamps a
creation date into each one. If you need byte-stable output, normalise the
timestamp, for example:

```bash
python - <<'PY'
import re, pathlib
p = pathlib.Path("Fig5.pdf")
p.write_bytes(re.sub(rb"/CreationDate \(D:\d+Z\)", b"/CreationDate (X)", p.read_bytes()))
PY
```

## Scope and honesty about what these are

**These are layout drafts, not the submitted artwork.** The version of record
went through an illustrator, and the submitted PDFs in `figures/`-style assets
were produced from vector sources, so re-running these scripts reproduces the
panel geometry and every plotted number, but not the final figure files
themselves.

What *is* exact is the data: every panel CSV carries its numbers, and the
scripts assert them. The per-panel CSVs are therefore the artefact to cite if
you want to check a specific value.

## Regenerating the panel tables

`data/v3_panels/build_panels.py` rebuilds 19 of the 20 panel CSVs straight from
the upstream result artifacts, asserting each cell as it goes. It needs those
artifacts, which are *not* in this repository (they are outputs of the training
and analysis runs). Point it at a workspace that has them:

```bash
cd manuscript/figures/data/v3_panels
COVEVOAGENT_ROOT=/path/to/workspace python build_panels.py
```

`figS17_backbone_radius.csv` is not produced by that script; its own header lines
record the source it was taken from.

## Panel numbering

Panel identifiers follow the v5 layout (Fig 1 with 4 panels, Fig 2 with 6,
Fig 3 with 6, Fig 4 with 5, Fig 5 with 6), which is the layout the submitted
manuscript uses. Earlier spec versions renumbered several panels; the per-panel
CSVs and their `SOURCE:` header lines record the mapping where it matters.
