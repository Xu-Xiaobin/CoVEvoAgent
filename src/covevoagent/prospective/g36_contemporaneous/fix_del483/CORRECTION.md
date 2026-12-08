# Correction — the full-export manifest's substitution labels are shifted by one past position 483

**Found 2026-09-15 while building G36 arm B, before any arm-B score was computed.** This is a defect in
`agent/prospective_leg/full_export/scripts/build_manifest_full.py`, and therefore in every artifact
derived from the full-export manifest (report §29's full-depth numbers and report §31's G36).

## The defect

The builder slices the reference-coordinate window `aln[318:541]` (223 alignment columns, spike
319–541), then does

```python
rbd = rbd_aln.replace("-", "")                    # gaps removed FIRST
subs = [f"{ref_rbd[i]}{RBD_START + i}{aa}"        # ... then indexed by the STRIPPED string
        for i, aa in enumerate(rbd[:len(ref_rbd)]) if aa != ref_rbd[i]]
```

Stripping before indexing collapses the two coordinate systems whenever the query carries a deletion
inside the window. **90.8% of rows (119,283 / 131,381) do**: the dominant 2025 RBD haplotype (47.1% of
sequences in 2025-10-01 → 2025-12-31, 2,221 distinct haplotypes) carries the deletion **`V483-`**,
along with the canonical KP.3/XEC-era set. Evidence, computed independently of the builder:

1. Re-inserting a single gap at the window's index 164 makes the modal haplotype differ from
   Wuhan-Hu-1 at **exactly 32 positions**, and they are the canonical 2025 RBD haplotype:
   `I332V, G339H, R346T, K356T, S371F, S373P, S375F, T376A, R403K, D405N, R408S, K417N, N440K,
   K444R, V445R, G446S, N450D, L452W, L455S, F456L, N460K, S477N, T478K, N481K, `**`V483-`**`,
   E484K, F486P, N487D, Q493E, Q498R, N501Y, Y505H`. Without the re-insertion the same string differs
   from Wuhan at 79 positions and its residues at 493/501/505 are `S/G/Q` instead of `E/Y/H`.
2. Marker check: with the gap aware mapping the modal carries `E493`, `Y501`, `H505`, `P486`;
   with the builder's mapping it does not.
3. Rows that retain 483 (9.2%, 223-residue strings) are unaffected — which is why canonical names at
   positions ≤ 483 dominate the token list and the defect stayed invisible.

## Consequence

For the 90.8% of rows carrying `V483-`:

| true position | builder's label |
|---|---|
| ≤ 483 | correct |
| ≥ 484 | **position under-reported by 1** (e.g. true `E484K` → token `V483K`) |

and for a sequence that is Wuhan-like in 484–540 the shift emits a **spurious token at every position
484→540** (wt = Wuhan[p], mutant = Wuhan[p+1]). Measured footprint on report §31's universe:
**323 of 952 tokens (33.9%) sit at positions ≥ 484**, of which **53 (5.6% of the universe) carry the
exact shifted-Wuhan signature** — pure artifacts (`E484G, C488Y, F490P, C525G, A520P, …`).

## The fix

`rebuild_tokens.py` re-derives every sequence's substitution list **from the Nextclade S alignment
with an explicit column → reference-position table** (`position = 319 + column − 318` for the window,
valid because the alignment reference's single gap column lies outside 319–541), so gaps are handled
in position space and never collapsed. Deletions are recorded separately (`n_deletions`,
`deleted_positions`) rather than silently shifting everything after them. The corrected token list is
the input to the re-run of G36 (both reference frames) and to arm B.

Products: `tokens_corrected.tsv`, `corrected_facts.json`, `evaluate_corrected.py` outputs, and the
re-run of G36's endpoint. The superseded numbers stay visible in report §31 with this correction
attached.
