# Third-party notices

CoVEvoAgent's own code is Apache-2.0 ([`LICENSE`](../LICENSE)); its documentation is
CC BY 4.0 ([`LICENSE-DOCS`](../LICENSE-DOCS)). This file lists the
third-party software, model components and data the project uses or redistributes,
with their own terms. Nothing here is relicensed by the project licences.

## 1. Redistributed third-party material

| Item | Source | Terms |
|---|---|---|
| `data/prepared/` — DMS splits | Starr et al. (2020) *Cell* 182:1295–1310 (ACE2 binding, RBD expression); Starr et al. (2022) *PLoS Pathog* 18:e1010951 (LY-CoV1404 escape), Bloom lab | Redistributed with citation. The splits contain no GISAID accession and no GISAID-derived sequence. |
| `data/antibody/` — PDB structures and Fv sequences | RCSB PDB entries 7MMO, 7MM0, 6XCM, 7C01, 7K8S, 7K8V, 7K8X, 7K8Z, 7K90, 7L3N | Credit the entries and their primary publications. Derived epitope tables and Fv FASTA files are the authors' own work. |

## 2. Software and model components

| Component | Upstream | Licence (as declared upstream; verify at source) |
|---|---|---|
| ESM2-650M (`esm2_t33_650M_UR50D`) | Meta / Facebook AI Research, via Hugging Face | **MIT** — not redistributed here |
| `fair-esm` | Facebook AI Research | MIT |
| PyTorch | pytorch.org | BSD-3-Clause |
| `transformers`, `peft`, `datasets`, `accelerate`, `safetensors` | Hugging Face | Apache-2.0 |
| DeepSpeed | Microsoft | Apache-2.0 |
| NumPy, SciPy, pandas, scikit-learn, umap-learn | NumFOCUS and others | BSD-family |
| Biopython | Biopython project | Biopython License Agreement (BSD-3-like) |
| Matplotlib | Matplotlib project | Matplotlib licence (PSF-derived, BSD-compatible) |
| PyYAML, openpyxl | their projects | MIT |
| tqdm | tqdm project | MIT / MPL-2.0 |
| pyarrow | Apache Arrow project | Apache-2.0 |
| requests | Python Software Foundation / Kenneth Reitz | Apache-2.0 |
| IQ-TREE 2, TreeTime, Nextclade, MMseqs2, librsvg | their projects | GPL-2.0 / see upstream / see upstream / GPL-3.0 / LGPL — external, not bundled |

The released LoRA adapters and task heads were trained on top of ESM2-650M and are the
authors' own work. The backbone itself is not redistributed.

## 3. Data sources and terms

### GISAID

The sequence data used in this work comes from **GISAID's EpiCoV database**. GISAID's
Database Access Agreement (DAA) does not permit redistribution of the sequences or of
sequence-derived tables; this repository ships code, not data, and contains no GISAID
accession list.

If you use these data you must obtain your own GISAID export and follow the DAA and
GISAID's [Citation and Acknowledgement Guide](https://gisaid.org/publish/). That guide
requires three separate actions:

1. **Introduction** — cite GISAID at first mention, using Khare et al. (2021), *China CDC
   Weekly* 3:1049–1051, [10.46234/ccdcw2021.255](https://doi.org/10.46234/ccdcw2021.255).
2. **Acknowledgements** — use this sentence verbatim, as the first sentence:

   > We gratefully acknowledge all data contributors, i.e., the Authors and their
   > Originating laboratories responsible for obtaining the specimens, and their
   > Submitting laboratories for generating the genetic sequence and metadata and sharing
   > via the GISAID Initiative, on which this research is based.

3. **Materials & Methods / Data availability** — give the sequence-set identifier
   (`EPI_SET_…`) or its DOI; GISAID's accompanying supplemental table must be used
   unaltered.

The only GISAID accession retained in the tree is the public reference
`EPI_ISL_402124` (Wuhan-Hu-1). Per-sequence tables are rebuilt from the user's own export.

### Other datasets

| Dataset | Citation | Terms |
|---|---|---|
| Starr et al. SARS-CoV-2 RBD DMS | Bloom lab, GitHub `jbloomlab` | See the upstream repository |
| Wilks et al. (2023) antigenic cartography | *Science* 382:eadj0070, [10.1126/science.adj0070](https://doi.org/10.1126/science.adj0070) | See the publication and its data statement |
| Wang et al. (2024) cross-era hamster sera | *J Virol* [10.1128/jvi.00948-24](https://doi.org/10.1128/jvi.00948-24) | See the publication and its data statement |
| ProteinGym (Notin et al. 2024) | [proteingym.org](https://proteingym.org) | See the upstream project |
| RCSB PDB entries | [rcsb.org](https://www.rcsb.org) | See RCSB PDB terms |
| Non-SARS-CoV-2 DMS panels (H3N2, H5N1, RSV F, rabies G, Lassa GPC, sarbecovirus survey) | Original publications and repositories | See each upstream source |
| EVEscape, MLAEP, E2VD baseline code | Their projects | Not redistributed |
| Daily case-count curves (not shipped) | JHU CSSE confirmed cases; CoVariants 21K/21L shares; Shanghai municipal reports for the local BA.2 window | Aggregate counts, not sequences; cite the sources; the Shanghai window is unofficial |

**Attribution correction.** The cross-era serology dataset is sometimes mis-cited as
“Grewar 2024”. That attribution is wrong. The correct citation is **Wang et al. (2024)**,
*J Virol* 98:e00948-24.

## 4. Citation

If you use the software, cite the repository as described in
[`CITATION.cff`](../CITATION.cff) and [`README.md`](../README.md). The paper is under
review; its citation will be added on acceptance.
