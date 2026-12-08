# Full-depth prospective leg — acceptance (2026-09-15)

**Verdict: ACCEPTED.** Every pre-declared endpoint reproduces the first pass exactly
(p@10/20/50 identical for all five rankings, the model's top-10 shortlist byte-identical), the
novelty share reproduces (59.42% vs 59.4%), and the two data weaknesses flagged in §12.1 (no QC
filter, month imbalance, censoring) move nothing. The single quantity whose *verdict* flips is
pooled Spearman; it is traced to the outcome's own resolution in the candidate tail (the model's
ranking did not change at all), it survives a random-tie-breaking negative control that rules
out the tie explanation, and it is depth-fragile while AUC and top-k are depth-stable.
**No claim is upgraded or downgraded**; report §12's reading stands, now on a window 42× larger.

Inputs: `g16/batch_manifest.tsv` (131,381 RBD-usable sequences, all inside the prospective
window ≥2025-07-10) · frozen 2022-12 model scores from `fitness_forecast_merged.tsv` ·
G11 552-mutation candidate cohort. Scripts: `scripts/acceptance_check.py`,
`acceptance_blocks.py`, `acceptance_ties.py`, plus inline tau-b/AUC checks. Machine output:
`acceptance.json`, `acceptance_blocks.json`, `acceptance_ties.json`, `acceptance_taub.json`,
`acceptance_auc.json`, `acceptance_tiebreak_control.json`, `acceptance_outcome_stability.json`.

## 1. Independent reproduction — exact

`acceptance_check.py` recomputes the endpoint from the manifest **without importing the
metrics script**. Result: **0 differences** against `prospective_metrics.json` on every p@k,
every Spearman and the hit count. The novelty share reproduces as **0.5942** (published
0.5942) — the first pass's headline 59.4% is confirmed at 42× depth rather than carried over.
`score` coverage: 1,057 manifest mutations, 1,057 scored, **0 missing, 0 extra**.

## 2. Thin sample → full export (the robustness statement)

| quantity | first pass (3,145 window seqs) | full export (131,381) |
|---|---:|---:|
| candidates / hits / base rate | 552 / 58 / 10.5% | 552 / **59** / **10.7%** |
| mutations observed in window | 192 | **1,057** |
| of which novel (absent from 2022) | 89 | **716** |
| novel mutation-sequence pairs | 59.4% | **59.4%** |
| v3 composite p@10 / p@20 / p@50 | 0.30 / 0.30 / 0.20 | **0.30 / 0.30 / 0.20** |
| v3 fitness | 0.30 / 0.30 / 0.22 | **0.30 / 0.30 / 0.22** |
| **DAPT PLLR (zero-shot)** | **0.60 / 0.35 / 0.22** | **0.60 / 0.35 / 0.22** |
| prevalence: last train-era frequency | **0.90 / 0.90 / 0.64** | **0.90 / 0.90 / 0.64** |
| prevalence: train-era max | 0.50 / 0.35 / 0.40 | **0.50 / 0.35 / 0.40** |
| AUC for the ≥1% outcome — DAPT PLLR | 0.639 | **0.634** |
| AUC for the ≥1% outcome — prevalence | 0.784 | **0.781** |
| model top-10 shortlist | — | **identical mutations, identical order** |

Every pre-declared top-k number is **unchanged to two decimals**, and the model's shortlist is
literally the same ten mutations in the same order (only the observed frequencies shifted, as
they must). The rarefaction is visible exactly where it should be: 192 → 1,057 observed window
mutations and 89 → 716 novel ones, while the novel *pair* share stays at 59.4% because it is
driven by the frequency of the dominant JN.1/KP.3 block, not by the depth.

## 3. Sensitivities for the two weaknesses flagged in the data check — all null

| variant | n seqs | hits | base | DAPT p@10 | v3 p@10 | prevalence p@10 | DAPT ρ | prevalence ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| published (all RBD-usable, no QC filter) | 131,381 | 59 | 0.107 | 0.60 | 0.30 | 0.90 | 0.270 | 0.122 |
| QC good+mediocre only | 121,384 | 59 | 0.107 | 0.60 | 0.30 | 0.90 | 0.233 | 0.096 |
| drop under-ascertained tail (≥2026-07) | 127,275 | 57 | 0.103 | 0.60 | 0.30 | 0.90 | 0.270 | 0.121 |
| high-volume core (to 2026-03) | 119,482 | 56 | 0.101 | 0.60 | 0.30 | 0.90 | 0.268 | 0.120 |
| month-balanced endpoint | 15 months | 58 | 0.105 | 0.60 | 0.30 | 0.90 | 0.270 | 0.131 |

Neither the missing QC filter nor the month imbalance (2025-09→2026-01 = 56% of the window) nor
the submission-lag censoring moves a single p@10. This closes the two caveats raised in §12.1.

**Cross-check against the per-quarter analysis** (produced independently by a parallel session in
`scripts/g29_quarter_sensitivity.py` → `quarter_sensitivity.json`; the five quarters sum to exactly
131,381 sequences). It corroborates both halves of this acceptance: the prevalence baseline's
p@10 is **0.90 in all five quarters** (2025Q3 60,403 sequences / 44 hits, 2025Q4 34,495 / 56,
2026Q1 24,584 / 58, 2026Q2 7,793 / 55, 2026Q3 4,106 / 56) with DAPT PLLR at 0.50–0.60, while the
pooled correlation ordering is **not** stable *within* the data — prevalence's ρ exceeds DAPT's in
2026Q3 (0.287 vs 0.174) and trails it in the other four quarters (0.121–0.216 vs 0.174–0.264).
A verdict that depends on which slice you average is exactly the fragility documented in §5, and
the endpoint that does not depend on it — top-k precision — never flips.

## 4. Strictly ordered W1 → W2 (full-depth counterpart of G30 Q3)

W1 = 2025-07-10→2025-12-31 (**94,898** sequences, 47 cohort hits) predicts the W2 outcome
(2026-01-01→2026-09-01, **36,483** sequences, 58 hits):

| ranking | p@10 | p@20 | p@50 | Spearman vs W2 |
|---|---:|---:|---:|---:|
| **persistence (W1 frequency)** | **1.00** | **1.00** | **0.98** | **0.752** |
| DAPT PLLR | 0.60 | 0.35 | 0.22 | 0.271 |
| v3 composite | 0.30 | 0.30 | 0.20 | 0.182 |
| prevalence: last train-era | 0.90 | 0.90 | 0.64 | 0.174 |
| prevalence: train-era max | 0.50 | 0.35 | 0.40 | 0.216 |

Identical to G30's thin-sample result (1.00/1.00/0.98 vs 0.60/0.35/0.22) on 42× more data.

## 5. The metric that moves — and why it is the metric's fragility, not the model

Pooled Spearman is the only quantity whose *verdict* flips between depths: a block bootstrap
makes Δρ(DAPT − prevalence) = **+0.148 [+0.018, +0.275]** at full depth (model ahead) while the
same comparison at thin depth was −0.007 [−0.144, +0.128] (indistinguishable). It cannot be a
model improvement, because **the model's ranking is byte-identical between the two runs**
(section 2) — so the flip must come from the baseline, the outcome, or the metric.

**Hypothesis 1 — the baseline's tie structure. Tested and refuted.** `last_train_freq` has only
187 distinct values over 552 candidates (largest tie group **71**, whose members share
2.79e-06, one observation in the train era's last week), while the model ranking is fully
untied. If ties mechanically punished the baseline, breaking them at random should help — a
negative control that adds **zero information** while granting the baseline the same ability to
spread that the model has. 500 random tie-breaks per ranking:

| ranking | pooled ρ as-is | ρ after random tie-breaking (500 draws) | τ-b as-is | τ-b after | AUC |
|---|---:|---|---:|---:|---:|
| DAPT PLLR | 0.270 | 0.270 [0.269, 0.271] | 0.197 | 0.196 | 0.634 |
| v3 composite | 0.103 | 0.103 [0.103, 0.103] | 0.073 | 0.073 | 0.601 |
| **prevalence: last train-era** | **0.122** | **0.122 [0.118, 0.125]** | 0.085 | 0.083 | 0.781 |
| prevalence: train-era max | 0.218 | 0.218 [0.218, 0.219] | 0.156 | 0.156 | 0.693 |

Nothing moves (thin depth behaves identically). Average ranks handle ties correctly; spreading
them at random has zero expected effect. Ties are therefore not the cause.

**Hypothesis 2 — the outcome's own resolution in the candidate tail. Supported.** The outcome
is only ρ = **0.66** stable between the two windows, and the instability is concentrated where
the candidates are:

| segment | outcome stability (thin vs full) | prevalence ρ thin → full | DAPT ρ thin → full |
|---|---:|---|---|
| head: top-100 by prevalence (35 hits at both depths) | **0.887** | +0.635 → **+0.651** | +0.288 → **+0.403** |
| tail: the other 452 (23 / 24 hits) | **0.571** | −0.031 → **−0.094** | +0.170 → **+0.218** |

At thin depth **449 of 552** candidates had a window frequency of exactly 0 (58 distinct
outcome values over the cohort); at full depth that drops to **211** (106 distinct values). The
full export therefore *resolves* the tail rather than merely re-measuring it — and 452 of the 552
candidates are tail, so pooled ρ is essentially a tail average, while the head (which drives
top-k and AUC) is unchanged. The baseline's pooled ρ fell from 0.202 to 0.122 because its tail
signal is ≈0 and the tail's outcome values moved; the model's rose for the mirror reason. The
pre-declared endpoints live in the head and did not move at all.

**Consequence for reporting.** Pooled rank correlation over a cohort dominated by
never-observed mutations is the **fragile** metric here (its verdict depends on window depth and
on a segment whose outcome is only ρ = 0.57 reproducible), whereas top-k precision and AUC are
stable to ≤0.005 across a 42× change in data and agree with each other:

| check | first pass | full export |
|---|---:|---:|
| AUC(hit) — prevalence | 0.784 | **0.781** |
| AUC(hit) — DAPT PLLR | 0.639 | **0.634** |
| **ΔAUC (prevalence − DAPT)** | **+0.145 [+0.050, +0.241]** | **+0.147 [+0.046, +0.250]** |
| ΔAUC (prevalence − v3 composite) | +0.188 [+0.076, +0.299] | +0.180 [+0.073, +0.292] |
| Spearman on the 113 candidates whose prevalence value is unique — prevalence / DAPT | 0.643 / 0.247 | **0.680 / 0.347** |
| same on the 59 candidates untied in *both* prevalence columns | 0.636 / 0.320 | **0.671 / 0.359** |

**The ρ flip is therefore not usable as evidence about the model** (the model did not change),
and no claim is upgraded from it. What the acceptance *does* establish is a methodological
finding in the same family as §22: a metric whose verdict depends on window depth must not be
the one a claim rests on, and the two endpoints that are depth-stable — top-k precision and the
AUC of the pre-declared ≥1% outcome — both keep prevalence ahead, at both depths, with a CI
excluding zero.

## 6. Methodological note for the block machinery

Effective sample size *shrinks* with depth: the φ ≥ 0.9 co-occurrence blocks over the 552
cohort go from 529 blocks / effective n 441.6 (thin) to **497 blocks / effective n 374.3**
(full, largest block 8, mean 1.11). With more sequences, more co-occurrence pairs clear the
threshold, so the frozen prereg's block structure — computed on the 3,145-sequence window —
**understates** the clustering that is visible at full depth. Same direction as G30's finding
(552 → 529.4); any future effective-n statement should be recomputed on the batch it applies to.

## 7. What this changed in the paper — applied

Numbers: p@10 0.30 / **0.60** / 0.90 (unchanged), base rate 10.5% → 10.7%, hits 58 → 59,
window 3,145 → 131,381, novelty 59.4% (unchanged). R8 was therefore updated in place rather
than rewritten, and the acceptance contributed two things worth having: the depth-stability
statement (all five rankings identical to two decimals), and the **AUC difference** between the
prevalence baseline and the zero-shot DAPT PLLR — +0.147 [+0.046, +0.250] — a tie-robust way of
saying what p@10 = 0.90 vs 0.60 says without resting on ten items.

Applied to: `report/paper_draft.md` / `paper_draft_zh.md` (**v0.3.4**, abstract + Methods-Data +
R8 design/results/reading/limits + overall limitations + supplement row S9) and
`report/paper_assets/v0.3_20260913/main.tex` (same R8 edits; braces 303/303, `$` 348 even,
`\begin`/`\end` 14/14, zero non-ASCII in the code region, `% [src: ...]` comments preserved),
with the asset manifest updated to v0.3.4. No figure changed, so this round is a `main.tex`
re-upload only.
