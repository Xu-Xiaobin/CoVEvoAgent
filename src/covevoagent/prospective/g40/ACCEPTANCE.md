# G40 — acceptance record

**Verdict: accepted as two completed negative arms. Neither candidate channel ships.**

| check | arm A2 | arm S |
|---|---|---|
| design frozen before any score | `g40_armA2_frozen.json` | `g40_serology_frozen.json` |
| frozen inputs intact at evaluation | `--check` green (3 + 2 derived) | 8/8 |
| identical pairing across arms | yes (same candidates, same mutations, same channel) | yes (same variants, same pairs) |
| stop-loss declared in advance | R1 (paired CI of Δρ includes 0), R2 (worse on the re-anchored stratum) | S1 (CI includes 0), **S2 (zero model reaches the embedding)** |
| stop-loss outcome | **R1 fires, R2 fires** | as-frozen: **S1 fires**; amendment A1: **S2 fires on both panels** |
| out-of-band channel | not shipped | not shipped (orientation hint only) |
| negative published | this file + `REPORT.md` / `REPORT_zh.md` | same |

## Contained decisions, stated rather than worked around

1. **A2 is the bounded form, and the boundary is pre-existing.** A v3-background switch to the 2025 era
   has no trained target (ceiling = Wuhan/BA.1/BA.2, recorded in the G34 asset). Scoring out of
   distribution and calling it a background effect is not a test; the scope decision stands as G34
   recorded it.
2. **The serology anchor had to move.** Grewar's distances are from D614G, which has 0 matched
   haplotypes; the XBB era is absent from `TITER_LINEAGE_MAP`. `AMENDMENT_SEROLOGY.md` records the
   measured coverage, the two changed items, and the fact that it was written before the amended
   numbers. Both results are reported.
3. **The zero model is the reason S2 exists.** Without it, amendment A1 would read as a positive
   ("embedding beats BLOSUM with a CI excluding 0"). The comparison with random groupings of matched
   size removes that reading.

## Known limitations, stated

* **A2**: 174 of 296 candidates carry a score on the ancestral arm only, because 31 of 103 substitutions
  are the background's own residue (the frozen rule drops the pair rather than inventing a substitution).
  The paired comparison therefore rests on 122 candidates, and that drop is not random with respect to
  position.
* **A2**: the onset of a background's modernity is measured by the modal haplotype over three months; a
  different window would move which substitutions are re-anchored.
* **S**: the embedding arm cannot represent the explicit reference string (the map is built over
  lineages), so anchored pairs are sequence-only.
* **S**: the human-map panel has 55 pairs over a handful of sera; at that size the zero-model p95 is 0.58
  and nothing is separable in either direction. The merged panel (153 pairs) carries the test.
* **S**: the consensus RBD is a modal-residue reconstruction; a different representative (e.g. the most
  abundant haplotype) could shift the Hamming/BLOSUM arms, which are already at zero.
