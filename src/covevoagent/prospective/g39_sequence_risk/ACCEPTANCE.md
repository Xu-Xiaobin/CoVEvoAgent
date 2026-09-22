# G39 leg 1 — acceptance record

**Verdict: accepted as a completed, negative leg. The stop-loss fired on both held-out beds.**

| check | result |
|---|---|
| frozen payload written before any sequence-level outcome | `g39_frozen.json`, sha256 `fe37af75…a9bc2` |
| frozen inputs unchanged | 8/8 hashes intact at evaluation time (evaluator refuses otherwise) |
| reference frame declared, and enforced by the evaluator | `pool`; `--frame deployed` is refused as a design change |
| pool records not mutated by the merge | asserted; the evaluator raises `SystemExit` if any gained an assay |
| comparability: A1 reproduces G26 | **exact to 4 dp at all four origins** (+0.0791 / −0.1819 / +0.1817 / +0.2005), candidate counts 541/383/267/159 reproduced |
| fit/held-out separation | primary rule chosen from the three fit origins only; held-out origin and contemporaneous bed read once |
| family evaluated whole | 5 rules × 5 beds with block-bootstrap CIs, permutation p-values and a tie-breaking control |
| L1 (held-out) | **fires** — A4 −0.1170 [−0.2581, +0.0309] vs B1 +0.3214 |
| L2 (contemporaneous) | **fires** — A4 −0.0032 [−0.1161, +0.1121] vs B1 +0.6956 |
| no rule added / threshold re-tuned after the held-out numbers | confirmed; the only post-run addition was baselines' recall, i.e. the declared endpoint applied to the declared baselines |
| negative published, triage label kept | this file, `REPORT.md`, `g39_results.json` |

## Defects found and fixed *before* the reported run

All four were caught by evidence rather than by inspection, and the first three would each have
changed a number that gets read as a finding:

1. **`X` runs counted as substitutions** in the contemporaneous table builder — 195 of 2000 sampled
   records dropped as "too divergent". Fixed by adopting the deployed `enumerate_mutations`
   semantics (`X` is ambiguous) plus the deployed `X_MAX = 0.10` gate. This is the same failure mode
   as G26 bug #1, which is why the builder now states the semantics it inherits.
2. **Merge mutated the pool in place**: `setdefault(m, {}).update(export_values)` gave the pool's own
   dicts an escape assay they never had, so the declared frame silently collapsed into the
   alternative one. Symptom: 290 mutations reporting a "corrupted frame" with no visible cause.
   Fixed by copying pool records and never writing to them, with an invariant that fails loudly.
3. **Key-name collision** between the pool (`ACE2_binding`) and the loop's table (`v3_ACE2_binding`)
   put both values into one z-mean for 974 mutations. Fixed by reconciling names on ingest.
4. **Frame applied globally instead of per era**: 83 export-only mutations stayed in when scoring the
   2021 era, producing 24 extra candidates at 2021-06 (565 vs 541) and moving A1 to +0.1074. Fixed by
   restricting channels to the era's own frame; A1 then reproduced G26 exactly.

## Known limitations, stated

* The contingency table has **no φ ≥ 0.9 block structure** at haplotype level (that construct is
  mutation-level, computed in G27/G30/G36), so the bootstrap resamples haplotypes and the intervals do
  not account for phylogenetic correlation. The direction of that omission is unknown, not favourable.
* The contemporaneous fate window is 12 months from a 2025-07 origin, so the last months are
  right-censored by submission lag; the trigger's own declared policy (G37) treats the same boundary.
* A5 is inapplicable on the 2021–2023 era by construction and is reported as such, not as a null.
* 18,527 of 149,747 contemporaneous records (12.4%) were dropped by the ambiguity gate; a batch with a
  different completeness profile could shift the haplotype inventory, though not the conclusion
  (prevalence wins by 0.48 ρ).
