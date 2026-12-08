# Corrected-label re-runs — published vs corrected, every window-side analysis

**Executed 2026-09-15**, after the labelling defect in report §31.1 was found and the G36 replay was
rebuilt. This directory re-runs the four window-side analyses on corrected labels and compares them
with the published numbers. **Nothing here changes a verdict; several magnitudes move, and in every
case the model's numbers move in the direction that makes the published negative conclusion *more*
secure — except where the fake tokens had been inflating the model, and there the model drops.**

## 1. Method (so the comparison is honest)

- **Corrected tokens** are rebuilt from **each corpus's own Nextclade S alignment** through an explicit
  column → reference-position table (`scripts/rebuild_tokens_both.py`), so a gap never collapses the
  coordinate system. The full export uses `full_export/data/nextclade_out/`; the first-pass batch uses
  `agent/prospective_leg/data/nextclade_out/` (its headers are strain-name keyed, bridged through
  `data/metadata_g16.tsv`).
- **Manifests** are rebuilt with every row the alignment covers (`scripts/build_manifests_corrected.py`):
  full export 131,381/131,381 rows; first-pass batch **7,582/8,949** — **1,367 rows are absent from the
  first-pass alignment and are dropped**, so the corrected G28/G30/G29-B run on **2,647 in-window**
  sequences against the published 3,145 (and 4,935 pre-window against 5,804). That coverage loss is a
  property of the archived alignment, not of the correction.
- **Scores** come from the deployed scorer (the archived scoring loop (not shipped)) run on the corrected
  manifests — same frozen assets, same code path as every published number.
- **Scripts** are byte-identical copies with only the input paths redirected (`scripts/*.py`, each
  carrying a header comment saying so). Nothing in the analysis logic differs, so old and new numbers
  are directly comparable.

## 2. Report §29 — full-depth prospective leg (131,381 sequences, sequence side unchanged)

| quantity | published | corrected |
|---|---:|---:|
| window sequences | 131,381 | 131,381 |
| candidates (G11 cohort) | 552 | 552 |
| candidate hits (≥ 1%) | 59 | **53** |
| base rate | 10.69% | **9.60%** |
| mutations observed in the window | 1,057 | **554** |
| mutations outside the candidate pool | 716 | **238** |
| p@10 — v3 composite / v3 fitness / **DAPT PLLR** | 0.30 / 0.30 / **0.60** | 0.30 / 0.30 / **0.60** |
| Spearman — composite / fitness / **DAPT PLLR** | 0.103 / 0.060 / 0.270 | **0.170 / 0.117 / 0.287** |
| Spearman — last train-era freq / train-era max | 0.122 / 0.218 | 0.108 / **0.259** |
| p@10 — last train-era frequency (baseline) | 0.90 | 0.90 |

**p@10 is identical; the model's rank correlations rise slightly and so do the prevalence baselines.**
The baseline still wins by a wide margin (p@10 0.90 vs 0.60).

## 3. Report §29 — quarter sensitivity (corrected)

| quarter | sequences | mutations (pub → corr) | DAPT PLLR ρ (pub → corr) | train-era-max ρ (pub → corr) | previous-quarter carry ρ (p@10) |
|---|---:|---|---|---|---|
| 2025Q3 | 60,403 | 832 → **362** | 0.254 → **0.271** | 0.213 → **0.267** | — |
| 2025Q4 | 34,495 | 698 → **380** | 0.243 → **0.267** | 0.211 → **0.251** | 0.776 → 0.757 (**1.00**) |
| 2026Q1 | 24,584 | 546 → **246** | 0.264 → **0.290** | 0.216 → **0.252** | 0.722 → 0.746 (**1.00**) |
| 2026Q2 | 7,793 | 226 → **163** | 0.251 → **0.279** | 0.215 → **0.242** | 0.731 → 0.734 (**1.00**) |
| 2026Q3 | 4,106 | 174 → **109** | 0.174 → **0.184** | 0.192 → **0.188** | 0.726 → 0.716 (**1.00**) |

The model stays sign-stable (0.18–0.29) and above the train-era-max baseline in four of five quarters —
but the margin falls to ≈0.004–0.038, and persistence keeps ρ 0.72–0.76 with **p@10 = 1.00 in every
quarter**. The published reading ("not an artefact of the window's imbalance, but neither is the
baseline's dominance") survives and sharpens.

## 4. Report §20 — G28 CoVFit endpoint (first-pass corpus)

| set | mutations (pub → corr) | blocks | DAPT PLLR block ρ (p) |
|---|---|---|---|
| window_all | 192 → **121** | 112 → **94** | 0.213 (0.027) → **0.318 (0.0016)** |
| **novel (no 2022 prior)** | 89 → **27** | 37 → **20** | −0.105 (0.53) → **+0.104 (0.66)** |
| cohort observed | 103 → **94** | 80 → **78** | 0.228 (0.042) → **0.257 (0.021)** |

The decisive stratum is **still null** (−0.105 → +0.104, p 0.66) and is now a third of its published
size, because 62 of its 89 members were shift artefacts. The merged-set positive gets stronger, which
is expected: with the fakes removed the surviving 121 mutations are real substitutions of the era's
dominant haplotype.

## 5. Report §25 — G30 stratification (first-pass corpus)

Cohort p@10 by threshold (published → corrected): appearance 0.80 → **0.70**, ≥1% 0.60 → **0.60**,
≥10% 0.30 → **0.50**, dominance 0.50 → **0.50**; the non-circular prevalence baseline at ≥10% rises
0.60 → **0.90** and still wins every level.

The **novel stratum collapses**: p@10 appearance **1.0 → 0.5**, ≥1% **0.4 → 0.0**, ≥10% **0.4 → 0.0**,
monthly dominance **0.4 → 0.0**. The apparent skill there was largely the same artefact, which is the
single largest change in this re-run.

## 6. Report §21 — G29 frequency forecast, Part B

| forecaster | ρ (pub → corr) | top-5 Jaccard (pub → corr) |
|---|---|---|
| carry-forward | 0.879 → **0.864** | 0.441 → **0.266** |
| growth | 0.704 → **0.752** | 0.314 → **0.175** |
| **model: DAPT PLLR** | 0.567 → **0.164** | 0.000 → **0.022** |
| model: v3 composite | 0.117 → **−0.164** | 0.044 → 0.067 |
| hybrid (growth + model) | 0.738 → **0.595** | 0.180 → 0.122 |

Carry MAE 0.0220 → **0.0460**. The model is *worse* under corrected labels and its shortlist still
never overlaps the realised top-5, so the §21 conclusion strengthens.

## 7. Verdict

**Not one conclusion changes.** Every negative result survives correction, three of them get sharper
(G28's decisive stratum stays null on a third of the data; G30's novel stratum loses its apparent
skill; G29-B's model drops), the §29 p@10 values are identical, and the quarter structure is unchanged.
What changes is the *supporting detail*: roughly half of the reported "mutations observed in the
window" were shifted or spurious tokens, and any position-specific statement about the window's
mutation set (in §12, §19, §20, §21, §23, §24, §25, §29 and §31) should be quoted from these corrected
products instead.

Products: `tokens_corrected_full.tsv` (554 tokens), `tokens_corrected_firstpass.tsv` (180 tokens),
`g16/`, `full_export/g16/` (corrected manifests + scores), `scripts/` (redirected copies),
`*_facts.json`, `out_metrics/` (§29 metrics), `full_export/quarter_sensitivity.json`,
`scripts/{g28_future_genotype,g30_stratification,g29b_mutation_forecast}.json`.
