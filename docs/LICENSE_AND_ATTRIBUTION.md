# Licence and attribution

> This document is a plain-language inventory, not legal advice. Where a licence matters to you,
> verify it at the upstream source before relying on it.

---

## 1. The licence for this project

**Decided on 2026-09-21 at the authors' instruction.** Two licences, split by what is being licensed:

| Item | Licence | File |
|---|---|---|
| **Source code** — `src/`, shell scripts, `manuscript/figures/*.py` | **Apache License 2.0** (SPDX `Apache-2.0`) | [`LICENSE`](../LICENSE) |
| **Documentation and figure assets** — `docs/`, `README.md`, `CITATION.cff`, `manuscript/` (figure PDFs and panel CSVs) | **CC BY 4.0** (SPDX `CC-BY-4.0`) | [`LICENSE-DOCS`](../LICENSE-DOCS) |
| `CITATION.cff` `license` field | `Apache-2.0` | Citation File Format allows only one `license` field, so it carries the software licence; the documentation licence is stated in `LICENSE-DOCS` |
| Attribution notices | — | [`NOTICE`](../NOTICE) |

**Why Apache-2.0 for the code.** It is OSI-approved, so it satisfies the journal's code-availability
expectation and the requirements of Zenodo/figshare; it carries an **explicit patent grant**, which is
the concrete mechanism that keeps a defensive-surveillance tool defensive downstream; it imposes no
copyleft, so a public-health lab or a company can adopt the surveillance loop without reviewing its own
code; and it is what the surrounding ecosystem uses (`fair-esm`, most bioinformatics tooling).
[`LICENSE_OPTIONS.md`](LICENSE_OPTIONS.md) records the alternatives and the trade-offs, including the
ones that were rejected (MIT for its silence on patents, GPL-3.0 for its copyleft reach, CC BY 4.0 for
software at all).

**What these licences do not cover.** Third-party components keep their own terms, and choosing a
licence here cannot and does not relicense anything listed in sections 3 and 4. In particular:

- **ESM2-650M base weights** are **not** in this repository and remain **MIT**, upstream;
- **GISAID data** was never redistributed and remains governed by the Database Access Agreement,
  independently of any software licence;
- the **DMS splits** in `data/prepared/` are derived from public Starr / Bloom-lab releases and are
  redistributed **with citation** — the authors are not the copyright holder of the underlying data;
- the **antibody files** in `data/antibody/` are public RCSB PDB entries and should be credited as
  such.

---

## 2. What this repository redistributes

| Redistributed here | Notes |
|---|---|
| Source code | Written by the authors, except where noted below |
| Released model checkpoints (LoRA adapters + head bundles) | Derived from ESM2-650M; the backbone itself is **not** redistributed |
| Frozen figure panel CSVs and result JSON copies | Derived from the sources in section 4 |
| Font files in `manuscript/figures/fonts/` | **Liberation** fonts — third-party, see section 3 |

**Not redistributed here:** ESM2-650M base weights, GISAID sequences or sequence-derived tables, and any
third-party DMS or serology dataset. See [`DATA.md`](DATA.md) and [`INSTALL.md`](INSTALL.md).

---

## 3. Software and model components

| Component | Upstream | Licence (as declared upstream — verify at source) |
|---|---|---|
| ESM2-650M (`esm2_t33_650M_UR50D`) | Meta / Facebook AI Research, via Hugging Face | **MIT** |
| `fair-esm` | Facebook AI Research | MIT |
| PyTorch | pytorch.org | BSD-3-Clause |
| `transformers` | Hugging Face | Apache-2.0 |
| `peft` | Hugging Face | Apache-2.0 |
| `datasets`, `accelerate` | Hugging Face | Apache-2.0 |
| `safetensors` | Hugging Face | Apache-2.0 |
| DeepSpeed | Microsoft | Apache-2.0 |
| NumPy, SciPy, pandas, scikit-learn, umap-learn | NumFOCUS and others | BSD-family |
| Biopython | Biopython project | Biopython License Agreement (BSD-3-like) |
| Matplotlib | Matplotlib project | Matplotlib licence (PSF-derived, BSD-compatible) |
| PyYAML | PyYAML project | MIT |
| tqdm | tqdm project | MIT / MPL-2.0 |
| pyarrow | Apache Arrow project | Apache-2.0 |
| openpyxl | openpyxl project | MIT |
| requests | Python Software Foundation / Kenneth Reitz | Apache-2.0 |
| **Liberation fonts** (shipped in `manuscript/figures/fonts/`) | Liberation Fonts project (Red Hat / DigiCert) | **SIL Open Font License 1.1** |
| IQ-TREE 2 *(external, not bundled)* | iqtree.org | GPL-2.0 — see upstream |
| TreeTime *(external, not bundled)* | Neher lab | see upstream |
| Nextclade 3.23.0 *(external, not bundled)* | nextstrain.org | see upstream |
| MMseqs2 *(external, not bundled)* | Steinegger lab | GPL-3.0 — see upstream |
| `rsvg-convert` / librsvg *(external, not bundled)* | GNOME | LGPL — see upstream |

The **Liberation fonts** are the one third-party asset redistributed inside this repository. If you
redistribute this repository further, keep their licence notice with them.

---

## 4. Data sources and their terms

**None of the following data is redistributed here.** Each has its own terms, and for GISAID those terms
are strict.

### GISAID

The sequence data used in this work comes from **GISAID's EpiCoV database**. GISAID's
**Database Access Agreement does not permit redistribution of the sequences or of sequence-derived
tables.** That is why this repository ships code instead of data.

If you use these data you must:

1. obtain your own GISAID EpiCoV export under your own credentials;
2. comply with the Database Access Agreement, including its limits on redistribution and on
   sharing derived tables;
3. include GISAID's required citation and acknowledgement in any publication, and communicate data
   availability the way GISAID's guide prescribes.

#### GISAID's own wording — three required actions

GISAID's *Citation and Acknowledgement Guide* requires **three** separate actions, not one. All three
are reproduced here because the release previously documented only the second, and the other two are
easy to miss until the submission system asks for them.

**(1) Introduction — cite GISAID as the data source.** At the first mention of GISAID data, add a
footnote pointing at one of the four citations below (the first three are for respiratory viruses, the
fourth for arboviruses):

| Citation | Link |
|---|---|
| Khare, S., et al (2021) *GISAID's Role in Pandemic Response.* China CDC Weekly, 3(49): 1049-1051 | [10.46234/ccdcw2021.255](https://doi.org/10.46234/ccdcw2021.255) |
| Elbe, S. and Buckland-Merrett, G. (2017) *Data, disease and diplomacy: GISAID's innovative contribution to global health.* Global Challenges, 1:33-46 | [10.1002/gch2.1018](https://doi.org/10.1002/gch2.1018) |
| Shu, Y. and McCauley, J. (2017) *GISAID: from vision to reality.* EuroSurveillance, 22(13) | [10.2807/1560-7917.ES.2017.22.13.30494](https://doi.org/10.2807/1560-7917.ES.2017.22.13.30494) |
| Wallau, G.L. and Abanda, N.N. et al (2023) *Arbovirus researchers unite.* The Lancet Global Health, 11(10) e1501-e1502 | [10.1016/S2214-109X(23)00325-X](https://doi.org/10.1016/S2214-109X(23)00325-X) |

GISAID's own example of the sentence:

> "… genomic sequences shared via GISAID, the global data science initiative¹ …"

**For this work the appropriate citation is the GISAID pandemics paper — Khare et al. (2021).**

**(2) Acknowledgements — the required sentence, verbatim.** This must be the **first sentence** of the
Acknowledgements section:

> We gratefully acknowledge all data contributors, i.e., the Authors and their Originating laboratories
> responsible for obtaining the specimens, and their Submitting laboratories for generating the genetic
> sequence and metadata and sharing via the GISAID Initiative, on which this research is based.

This is the authoritative wording, transcribed from the guide. Note the `i.e.,` — the earlier draft in
this repository had `i.e.` without the comma; the text above is the one to use.

**(3) Materials & Methods / Data Availability — a sequence-set identifier.** Data availability is
communicated through the identifier for the set of sequences and metadata used, either by stating the ID
or by deep-linking to the DOI GISAID mints for it. GISAID's examples:

> "The findings of this study are based on metadata associated with 8,949,097 sequences available on
> GISAID up to March 18, 2022, via gisaid.org/EPI_SET_220330me."

> "… and accessible at doi.org/10.55876/gis8.220330me."

A **supplemental table** is generated alongside the identifier and its DOI, and GISAID requires it to be
used **in its original form, without alteration, redaction or other comment**.

Neither the identifier nor its DOI nor that table is recorded in this release — none of the three can be
produced from the repository, and none of them belongs in it.

**Verified against:** the *GISAID Citation and Acknowledgement Guide* (supplied by the authors,
2026-09-21). The public landing page for this guidance is <https://gisaid.org/publish/>. The wording
above is transcribed from the guide text, not reconstructed from other papers.

#### One further GISAID condition worth checking before submission

The same guide describes a **temporary publishing embargo**: third-party users may not release
public-facing content — including preprints — that uses **embargoed** data without the written consent
of the data submitter, and publishing such findings requires first initiating collaboration with the
submitters. This is a submission-side check, not a packaging one:

> **To check on your side:** confirm that no sequence in `spikeprot0723`, or in the two 2024–2026
> prospection exports, was still under GISAID's temporary publishing embargo at the time of
> submission. The datasets are described in `DATA.md` §2, and the export filters are recorded there so
> the question can be answered from your own GISAID account.

#### Why this release carries no accession list

A full accession listing **cannot be produced from this release and should not be published inside it**:
the accessions are GISAID-derived and the Database Access Agreement constrains re-publishing them.
GISAID's own mechanism for this situation is a permanent, citable identifier for a defined set of
sequences and metadata, which satisfies a journal's data-availability requirement *without* re-publishing
the accessions themselves. That route is used for the manuscript rather than a listing in this
repository.

The export filter that defines the set is documented in `docs/DATA.md`, so an identifier derived from it
matches the sequences actually analysed.

#### What "a GISAID-DAA violation" actually means, concretely

The phrase is abstract, so here is the concrete version. GISAID grants access to EpiCoV on condition
that the data are **used, not re-published**. Two files that were in this repository before packaging
illustrate the problem exactly. During packaging, a per-sequence table shipped in the release looked
like this (first row, abbreviated):

```
sequence_id      collection_date  lineage  country  host   ...  rbd_sequence
EPI_ISL_19440109 2024-09-13       XDV.1    Jingmen  Human  ...  RVQPTESIVRFPNVTNLCPFHEVFNATRFASVYAWNRTRISNCVADYSVLYNFA...
```

Three things in that one line are restricted:

1. **the accession** — `EPI_ISL_19440109` identifies a specific deposited isolate, whose submitter
   consented to GISAID's terms, not to redistribution here;
2. **the sequence** — the `rbd_sequence` column holds a **222–223-residue amino-acid sequence** derived
   from that isolate's deposited genome (measured: 196 rows at 222 aa, 4 at 223 aa in a 200-row
   sample; the G40 candidate table was 223 aa throughout);
3. **the combination** — even the accession *alone* is treated as restricted, because accession →
   sequence is a one-way lookup for anyone with GISAID access.

So a table like that is not "metadata about our analysis" — it is a **copy of GISAID's data**, and
redistributing it is what the DAA forbids. It applies regardless of whether the accession or the
sequence is the "real" content.

Five such files were found and removed (see the table below); 27,205 accession-bearing rows in total.
The test applied from then on, and enforced by the internal checker, is mechanical: **no GISAID
accession other than the Wuhan-Hu-1 reference `EPI_ISL_402124` may appear anywhere in the tree, and no
long amino-acid run may appear outside the documented public datasets.** Mutation *sets* derived from
those sequences (e.g. `"I332V;G339H;K356T;…"`) are the project's own derived annotation and are
retained — that is the distinction between "we analysed GISAID data" and "we redistributed GISAID
data".

#### How the rule was applied, file by file

The redistribution rule was enforced by inspection, not asserted. During packaging (2026-09-21) the
released tree was swept for GISAID accession identifiers and for embedded amino-acid sequences, and two
categories were removed. Their identity, sizes and SHA-256 values are recorded in the project's
internal handover material rather than in a redistributed file:

| removed | why |
|---|---|
| Per-sequence deployment tables produced by the surveillance loop — `batch_manifest*.tsv` (3 files: 7,582 / 8,949 / 3,092 rows), `tokens_corrected_firstpass.tsv`, and the G40 arm-A2 candidate table `armA2_candidates.tsv` (645 extracted RBD sequences) | every row pairs a GISAID accession with an extracted RBD amino-acid sequence, i.e. a sequence-derived table |
| GISAID accession strings quoted as illustrative examples in two small annotation files — `orchestration/decision_ledger.json` and `prospective/full_export/data/merge_report.json` | the surrounding numbers are ours and were kept unchanged; only the accession strings became `REDACTED_GISAID_ACCESSION` plus an explicit redaction note |

The affected `MANIFEST*.sha256` files now carry these as `NOT_SHIPPED` lines with the reason and the
original hash, which is the convention those manifests already used for non-distributed inputs — no
entry was silently dropped.

What remains, deliberately:

- **the Wuhan-Hu-1 reference accession `EPI_ISL_402124`** — used as `reference_spike_id` in the
  pretraining configs and as the reference sequence in several scripts. This is public reference
  genome data, not a circulating isolate.
- **the frozen pre-registration payloads** (`frozen_predictions_v2.json`, `frozen_predictions_v3.json`)
  — mutation sets, dates and hashes, i.e. the frozen predictions themselves, plus the reference
  accession. No per-isolate sequence and no isolate accession. Their scientific content is unchanged
  and they remain hash-pinned by the accompanying `MANIFEST*.sha256`.
- **the shipped DMS splits** in `data/prepared/` — shown by inspection to contain **no** GISAID
  accession and a single `flank_source` value (`Wuhan_Hu_1_WT`); see that directory's `README.md`.
- **the pipeline code**, which reads a GISAID export at run time and never bundles one.

Where a consumer needs a per-sequence table, the release documents the path it expects and the table is
regenerated from the user's own export.

### Third-party datasets

| Dataset | Citation | Terms |
|---|---|---|
| Starr et al. SARS-CoV-2 RBD DMS (ACE2 binding, RBD expression, LY-CoV1404 escape) | Starr et al., Bloom lab — GitHub organisation `jbloomlab` | See the upstream repository |
| Wilks et al. 2023 antigenic cartography ID50 titres | Wilks et al., *Science* **382**:eadj0070 — [10.1126/science.adj0070](https://doi.org/10.1126/science.adj0070) | See the publication and its data statement |
| Wang et al. 2024 hamster-sera cartography | bioRxiv [10.1101/2024.04.05.588359](https://doi.org/10.1101/2024.04.05.588359); *J Virol* [10.1128/jvi.00948-24](https://doi.org/10.1128/jvi.00948-24) | See the publication and its data statement |
| ProteinGym (Notin et al. 2024) | [proteingym.org](https://proteingym.org) | See the upstream project |
| PDB 7MMO — bebtelovimab / LY-CoV1404 Fab + Spike S1 | [RCSB 7MMO](https://www.rcsb.org/structure/7MMO) | See RCSB PDB terms |
| PDB 7MM0 — B1-182.1 complex | [RCSB 7MM0](https://www.rcsb.org/structure/7MM0) | See RCSB PDB terms |
| Non-SARS-CoV-2 DMS panels (H3N2 HA, H5N1 HA, RSV F, rabies G, Lassa GPC, sarbecovirus homolog survey) | Original publications and repositories | See each upstream source |
| Third-party baseline code referenced in comparisons (EVEscape, MLAEP, E2VD) | Their own projects | **Not redistributed** — obtain from those projects |
| **Daily case-count curves** (`curves_daily_global.csv`, `curves_daily_china.csv`) — **not shipped** | **Johns Hopkins University CSSE** confirmed-case series; **CoVariants** (21K / 21L) variant-share series; **Shanghai municipal daily reports** for the local BA.2 window | See the provenance table below. **Not GISAID-derived**; these are aggregate counts, not sequences. |

### Provenance of the daily case-count curves

These two files feed the deployment panels. Their provenance was **corrected by the authors** during
packaging (the earlier internal note said only "user-provided"), and it is recorded here because the
provenance had not been written down anywhere in the repository:

| strain | scope | source | how it was derived | window | days | cumulative cases |
|---|---|---|---|---:|---:|---:|
| Wuhan-Hu-1 | global | JHU CSSE `jhu_confirmed_global.csv` (289 rows) | row-summed, then differenced to daily | 2020-01-22 → 2020-12-31 | 345 | 83,778,622 |
| Wuhan-Hu-1 | China | same file, `Country/Region = 'China'` (34 provinces) | summed, then differenced to daily | 2020-01-22 → 2020-12-31 | 345 | 102,591 |
| BA.1 | global | JHU × CoVariants 21K | daily global total × Omicron share (biweekly shares linearly interpolated to daily, weighted by sequencing countries) | 2021-10-01 → 2022-09-30 | 365 | 123,670,872 |
| BA.1 | China | — | structural absence: no domestic BA.1 wave | — | 0 | — |
| BA.2 | global | JHU × CoVariants 21L | as above | 2021-10-01 → 2022-09-30 | 365 | 127,326,299 |
| BA.2 | China | Shanghai municipal reports (`shanghai.csv`, `daily_cases` column, confirmed + asymptomatic-converted) | unofficial source | 2022-02-26 → 2022-06-11 | 106 | 628,177 |

Verified against the shipped files during packaging: 345 + 345 + 365 + 365 rows for the four global /
China series, 106 rows for the Shanghai window, and the strain set is exactly
`{Wuhan-Hu-1, BA.1, BA.2}` — i.e. the table above matches the files row for row.

**Two attribution limits to state in the paper.** The global series is **JHU CSSE** data (cite the JHU
CSSE COVID-19 Data Repository; its terms are its own, not this project's). The China BA.2 window rests
on **unofficial** municipal reports and is the weakest link in the chain — if a reviewer challenges it,
that window is the one to caveat or drop. The BA.1/BA.2 global curves are a **composite** (counts from
one source, variant shares from another, interpolated), so they should be described as derived rather
than as an observed case series.

### Attribution correction — please propagate

This dataset is sometimes mis-cited as **"Grewar 2024"**. **That attribution is wrong**: there is no
author named Grewar on that work.

The correct citation is **Wang et al. 2024**:

> Wang et al. (2024). Antigenic cartography with hamster sera. bioRxiv 10.1101/2024.04.05.588359;
> published in *Journal of Virology*, 10.1128/jvi.00948-24.

If you take a citation for that dataset from anywhere in this project's history, use the Wang et al.
reference above.

---

## 5. Citation

If you use this software, please cite the paper. The paper is the citable object; this repository is
the code that produced it.

| What | Identifier |
|---|---|
| Paper | **under review — no DOI yet.** It will be added here and in `CITATION.cff` on acceptance |
| Repository | <https://github.com/Xu-Xiaobin/CoVEvoAgent> |
| Licence | **Apache-2.0** for the code; **CC BY 4.0** for the documentation and figure assets |

`CITATION.cff` is a valid Citation File Format 1.2.0 document. Its title, abstract, keywords, licence and
repository URL are real. It carries **no `authors` key**: author names are deliberately not recorded in
this repository, which is a decision rather than an omission, and the paper carries the full author list
with affiliations and ORCIDs. Keys with no value — `doi`, `date-released`, `preferred-citation` — are
**omitted rather than filled with filler text**, so nothing unset is ever rendered.

---

## 6. Safety and dual use

The authors' positioning is deliberate and is part of how this work should be used: **no part of this
code generates or designs enhanced sequences.** The engine reads natural sequences and produces scores,
rankings and auditable briefs. It does not propose modifications and does not optimise for increased
transmissibility, immune escape, or virulence. Use it for defensive surveillance and functional triage
over natural sequences only.
