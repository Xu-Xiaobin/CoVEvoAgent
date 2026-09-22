# Why this repository is licensed the way it is

**Status: decided and applied (2026-09-21).** Source code: **Apache-2.0** ([`../LICENSE`](../LICENSE)).
Documentation and figure assets: **CC BY 4.0** ([`../LICENSE-DOCS`](../LICENSE-DOCS)).

This file records the decision and the reasoning behind it, because the choice is not arbitrary for a
repository like this one. It is not legal advice; where a licence matters to you, read the licence text
and verify it at the upstream source.

---

## 1. What you are licensing — and what you are not

Several different things live in this repository and they do **not** all carry the same licence.

| component | who owns it | licence / status |
|---|---|---|
| **The authors' code** (`src/`, `manuscript/figures/*.py`, the shell scripts) | the authors | **Apache-2.0** ([`../LICENSE`](../LICENSE)) — the only component this project licenses |
| **Documentation, figure assets, frozen panel CSVs** | the authors | **CC BY 4.0** ([`../LICENSE-DOCS`](../LICENSE-DOCS)) |
| **ESM2-650M base weights** (`facebook/esm2_t33_650M_UR50D`) | Meta / Hugging Face | **not in this repository**; upstream is **MIT**, downloaded by the user |
| **The shipped DMS splits** (`data/prepared/`, 27 MB) | derived from public Starr / Bloom-lab releases | redistributed **with citation**; the authors are not the copyright holder |
| **The shipped antibody files** (`data/antibody/`, 22 MB) | public PDB entries | redistributed as public structures; cite the entries |
| **Third-party data** (serology titres, case counts, GISAID sequences) | their producers | **not redistributed here**; each keeps its own terms |

The decision therefore had one real degree of freedom — **the licence on the source code** — since the
frozen JSON payloads and the panel CSVs in the same tree are *data*, not code.

---

## 2. Constraints that actually matter here

1. **A journal and a code archive both want one clear licence.** Genome Medicine's data-availability
   policy expects code to be available under an OSI-approved licence; Zenodo/figshare will record
   whatever you put in `LICENSE`.
2. **A patent clause may matter.** The work is defensive public-health surveillance. If you want to
   prevent a downstream user from patenting a derivative of your pipeline, Apache-2.0's explicit
   patent grant is stronger than MIT's silence.
3. **You probably want permissive, not copyleft.** GPL-3.0 would make the code incompatible with
   several downstream surveillance deployments and with some institutional review processes. Nothing
   in your contributions requires copyleft.
4. **Scientific documentation is not code.** Applying a software licence to `docs/` and the figure
   panel CSVs is normal practice but not ideal; the conventional fix is CC-BY-4.0 for the docs and
   figures, with the software licence for the code.
5. **GISAID data must not be relicensed.** No licence you choose can relicense GISAID-derived
   sequence data — the Database Access Agreement governs that separately, and the release ships none
   of it. Say so explicitly in `docs/LICENSE_AND_ATTRIBUTION.md` (it already does).

---

## 3. The realistic options

| licence | SPDX id | what it gives a user | what it costs you | used by |
|---|---|---|---|---|
| **Apache License 2.0** | `Apache-2.0` | use, modify, redistribute, commercial use; **explicit patent grant**; must keep `NOTICE` and state changes | a longer, more formal file; some downstream mixing friction with GPL-2.0-only | TensorFlow, Kubernetes, `fair-esm`, most bioinformatics infrastructure |
| **MIT** | `MIT` | the same permissions in ~10 lines, no patent language | silence on patents and on trademark | PyTorch, NumPy, the `transformers` ecosystem, most academic code |
| **BSD 3-Clause** | `BSD-3-Clause` | MIT plus a no-endorsement clause | same patent silence as MIT | scikit-learn, SciPy |
| **GPL-3.0** | `GPL-3.0-only` | copyleft: derivatives must stay open | **incompatible with several deployments and with some journal/industry reuse**; the launchers and the reporting harness would all be covered | IQ-TREE, some phylogenetics tools you cite |
| **CC-BY-4.0** | `CC-BY-4.0` | attribution-only reuse | **not designed for software**; no patent or source-form provisions | data and documentation |

**Mixing.** If you want the strongest provenance signal for the pipeline code, a two-licence layout is
standard and unambiguous:

```
LICENSE                 ->  Apache-2.0   (the source code)
LICENSE-DOCS            ->  CC-BY-4.0    (docs/, manuscript/figures/, data/prepared/README.md)
```

`CITATION.cff` then carries `license: Apache-2.0`.

---

## 4. The decision

**Apache-2.0 for the code, CC BY 4.0 for the documentation and figure panels** — chosen by the authors
on 2026-09-21, applied in the same round.

Why this one, for this repository specifically:

- it is OSI-approved, so it satisfies the journal's code-availability expectation and Zenodo;
- the **explicit patent grant** is the reason to prefer it over MIT here: the work is defensive, and a
  patent grant is the concrete mechanism that keeps it defensive downstream;
- it imposes no copyleft, so a public-health lab or a company can adopt the surveillance loop without
  a legal review of its other code;
- it is what the surrounding ecosystem uses (`fair-esm`, most bioinformatics tooling), so a reader
  meets no surprise;
- the `NOTICE` requirement gives you a place to record the GISAID acknowledgement and the third-party
  attributions in a machine-visible file.

**MIT** was the runner-up and would have been a perfectly respectable choice — it is what `transformers`
and `PyTorch` use — but it says nothing about patents, and for a defensive-surveillance project the
explicit grant is the point.

**No licence is applied to the ESM2 weights** (upstream MIT, not shipped) **or to GISAID data** (never
shipped, governed by the Database Access Agreement).

---

## 5. Where the decision is recorded

| location | what it says |
|---|---|
| [`../LICENSE`](../LICENSE) | the full Apache-2.0 text |
| [`../LICENSE-DOCS`](../LICENSE-DOCS) | CC BY 4.0 for documentation and figure assets |
| [`../CITATION.cff`](../CITATION.cff) | `license: Apache-2.0` (the format allows one field, so it carries the code licence) |
| [`LICENSE_AND_ATTRIBUTION.md`](LICENSE_AND_ATTRIBUTION.md) §1 | the same split, plus what the licences do **not** cover |
| [`../README.md`](../README.md) → Licence and citation | the reader-facing statement |
| [`../NOTICE`](../NOTICE) | attribution notices, including the GISAID acknowledgement |

Any of these can be changed in one edit if the authors later prefer a different licence; the reasoning
above is recorded so that the change can be a deliberate one.
