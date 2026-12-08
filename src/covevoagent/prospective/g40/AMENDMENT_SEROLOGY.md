# G40 serology arm — amendment A1, written before the amended numbers are computed

## What the frozen design could not run

The freeze (`g40_serology_frozen.json`) declared two panels: **Wilks 2023** (ID50 titer distances) and
**Grewar 2024** (published antigenic distances, measured *from D614G*). The Wilks panel ran and is
recorded in `g40_serology_results_asfrozen.json`. The Grewar panel **could not run as written**, and the
reason is a property of the data rather than of the analysis:

* Grewar's distances are relative to **D614G**, so the panel needs D614G as one member of every pair;
* the embedding map covers **8,050 haplotypes whose `dominant_lineage` is assigned**, and
  `TITER_LINEAGE_MAP` has no entry for D614G — no haplotype in that set carries it as its dominant
  lineage, so it has **0 matched haplotypes** and cannot be represented;
* the XBB / EG.5 / JN.1 era variants that carry Grewar's strongest signal (merged distances 6.6–7.9)
  are likewise **absent from `TITER_LINEAGE_MAP`** — the map predates them — so they were not even
  requested. BA.3 is in the map but has **0 matched haplotypes**.

Measured coverage: **11 of 21 requested variants** are representable (B.1.1.7, B.1.351, B.1.617.2,
B.1.621, BA.1, BA.1.1, BA.2, BA.2.12.1, BA.4/BA.5, C.37, P.1).

**So the as-frozen verdict rests on one panel with 47 pairs, and the pre-registered macro test — the one
whose published value (0.886) sat next to a BLOSUM control of 0.777 — was never evaluated by it.** That
is stated here rather than silently absorbed.

## Amendment A1 — what changes, and what does not

**Changes (two, both forced by coverage):**

1. **Anchor = the Wuhan reference**, not D614G. The reference is in the same coordinate frame as the
   sequence baseline and is what the sequence distances are measured against, so the two arms stay
   paired on identical pairs of identical sequences. The anchor's own representation is the **Wuhan
   RBD string from the reference FASTA**, not a haplotype consensus — an explicit, declared departure
   from the haplotype-consensus rule, taken because the reference is the only Wuhan representation the
   map's coordinate frame supports.
2. **Variant set extended** to the XBB / EG.5 / JN.1 era, assigned with the **same `dominant_lineage`
   prefix rule** and the **same ≥ 5 haplotype floor**, so no new assignment logic is introduced.

**Does not change:** the distance definitions, the four arms (embedding, Hamming, BLOSUM62, zero model),
the metric, the pairing, the bootstrap, and the stop-loss. `S1` still fires if the paired CI of
`rho(embedding) − rho(BLOSUM)` includes 0.

## Why this is an amendment and not a re-tune

It is written **before** any amended number is computed, it is forced by a measured coverage fact rather
than by a result, and it does not touch a threshold. Both the as-frozen and the amended results are
reported; the as-frozen one is not withdrawn.
