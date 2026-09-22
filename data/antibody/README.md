# `data/antibody/` — antibody structures and derived Fv sequences

Inputs for the v4-escape series (Fig 4d, Supplementary S14/S15). Everything here
derives from **public PDB entries**; nothing is GISAID-derived and nothing is
private.

## Contents

| Path | What it is | Source |
|---|---|---|
| `7MMO.pdb` | LY-CoV1404 (bebtelovimab) Fab + Spike S1, 2.43 Å | PDB **7MMO** |
| `7MM0.pdb` | B1-182.1 complex — used only as a Fig 2d backbone illustration | PDB **7MM0** |
| `bebtelovimab_fv.fasta` | Fv heavy + light chains extracted from 7MMO | derived from 7MMO |
| `bebtelovimab_epitope_distances.tsv` | per-RBD-position minimum Cα distance to the Fab | derived from 7MMO |
| `bebtelovimab_prep_report.json` | how the extraction was done: chain lengths, the alignment offset, and the 194 mapped RBD positions | derived from 7MMO |
| `multi/*.pdb` | the eight structures behind the NY-mAb / Tier-2 panels | PDB **6XCM, 7C01, 7K8S, 7K8V, 7K8X, 7K8Z, 7K90, 7L3N** |
| `multi/antibody_fv_sequences.json`, `multi/*_fv.fasta` | Fv sequences extracted from those structures, plus GenBank-derived sequences | derived, plus GenBank |
| `multi/tier2_train_fv.fasta` | the training fold of the 22-condition Tier-2 panel | derived |
| `multi/epitope_distances/*.tsv` | per-antibody epitope-distance tables (11 antibodies: C002, C105, C110, C121, C135, C144, CR3022, LY-CoV016, LY-CoV555, REGN10933, REGN10987) — the same construction as the bebtelovimab table, one file per antibody | derived from the structures above |

## A trap worth knowing about: 7MMO vs 7MM0

These two identifiers differ by one character and are **different complexes**:

- **7MMO** (letter O) is LY-CoV1404 + Spike S1. The bebtelovimab epitope-distance
  feature in the v4-escape model is computed from this entry.
- **7MM0** (digit zero) is the B1-182.1 complex — a *different antibody*.

The epitope inset in the escape panel was originally labelled 7MM0 by mistake. If
you reproduce the feature, use **7MMO**, and keep the structure file consistent
with the prior it produces.

## How the epitope feature is built

`bebtelovimab_epitope_distances.tsv` gives, for each of the 194 mapped RBD
positions, the minimum Cα distance from that residue to any Fab atom. Six
positions fall under 6 Å (440, 441, 446, 500, 501, 502) and all six lie in the
receptor-binding motif — which is the consistency check to run if you rebuild it.

The v4-escape Stage C config uses this table twice: as the `epitope_distance`
feature column, and as an attention prior via `attn_reg_weight` (a soft penalty
pulling cross-attention toward the epitope).

## Licence and citation

PDB entries are redistributed under the RCSB PDB terms and require citation of the
original structure papers. See `docs/LICENSE_AND_ATTRIBUTION.md`. The derived
tables and FASTA files are products of this project, computed from those entries.
