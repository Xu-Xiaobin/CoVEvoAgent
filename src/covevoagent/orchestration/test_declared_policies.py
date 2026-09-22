"""G37 items 3+4 — targeted tests for the two declared policies, with heavy imports stubbed."""
import sys, types, csv, json, tempfile, os
from pathlib import Path

# ---- stub every heavy/imported name so the module body loads without torch or the ESM stack ----
def stub(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items(): setattr(m, k, v)
    sys.modules[name] = m
    return m

class _Any:
    def __getattr__(self, k): return _Any()
    def __call__(self, *a, **k): return _Any()

stub("numpy", array=_Any(), mean=lambda x: sum(x)/len(x), argsort=lambda x: list(range(len(x))))
for n in ("torch", "transformers"):
    sys.modules[n] = types.ModuleType(n)
sys.modules["torch"].__getattr__ = lambda k: _Any()
sys.modules["transformers"].__getattr__ = lambda k: _Any()
stub("build_spike_datasets", detect_metadata_columns=None, normalize_sequence=None, stream_fasta=None)
stub("prepare_rbd_aligned", DEFAULT_SUSPICIOUS_PREFIXES=(), extract_rbd=None, read_reference_from_fasta=None)
stub("score_fitness_mutations", AA={}, BASE_MODEL="", DAPT_ADAPTER="", ESCAPE_CSV="", V3_CONFIG="",
     V3_MODEL_DIR="", label_stats_from_train=None, reference_rbd=None, site_priors=None)
stub("p0_voc_hitrate", load_voc_set=None)

from covevoagent.surveillance import surveillance_loop as g16

fails = []
def check(label, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {label}: {got!r}")
    if not ok: fails.append(label)

class A:
    def __init__(self, **kw):
        for k, v in kw.items(): setattr(self, k, v)

# ---------- item 4: escape-channel policy ----------
print("--- item 4: --escape-channel policy ---")
ch, d = g16.resolve_escape_channel(A(escape_channel=None, v4_target=None))
check("default channel", ch, "v3"); check("default declared=False", d["declared"], False)
check("default note says v3/ancestral", "ancestral" in d["note"], True)

ch, d = g16.resolve_escape_channel(A(escape_channel="v3", v4_target=None))
check("explicit v3", ch, "v3"); check("explicit v3 declared", d["declared"], True)

ch, d = g16.resolve_escape_channel(A(escape_channel="v4:Omicron_BA1", v4_target=None))
check("v4 target", ch, "v4:Omicron_BA1"); check("v4 target recorded", d["target"], "Omicron_BA1")
check("v4 mode", d["mode"], "v4_stageC_escape_head")
check("v4 note warns non-comparable", "NOT comparable" in d["note"], True)

ch, d = g16.resolve_escape_channel(A(escape_channel=None, v4_target="Wuhan_Hu_1"))
check("legacy alias maps to v4", ch, "v4:Wuhan_Hu_1")
check("legacy alias is declared", d["declared"], True)

for bad, label in ((A(escape_channel="v4:BA5", v4_target=None), "untrained target"),
                   (A(escape_channel="v5", v4_target=None), "unknown channel"),
                   (A(escape_channel="v3", v4_target="Omicron_BA1"), "both flags")):
    try:
        g16.resolve_escape_channel(bad); check(f"refuses {label}", "no error", "refusal")
    except SystemExit as e:
        check(f"refuses {label}", "refusal", "refusal")

# ---------- item 3: information boundary ----------
print("--- item 3: as-of cutoff policy ---")
tmp = Path(tempfile.mkdtemp())
man = tmp / "batch_manifest.tsv"
with open(man, "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["sequence_id", "collection_date", "mutations"])
    w.writerow(["s1", "2022-01-02", "N501Y"]); w.writerow(["s2", "2022-01-07", "E484A"])
    w.writerow(["s3", "2022-01-04", "S371L"])

asof, src, mx = g16.resolve_asof(A(as_of=None), str(man))
check("cutoff from manifest max", asof, "2022-01-07"); check("cutoff max reported", mx, "2022-01-07")
check("cutoff source names the manifest", "manifest" in src, True)
asof, src, _ = g16.resolve_asof(A(as_of="2022-03-01"), str(man))
check("explicit --as-of wins", (asof, src), ("2022-03-01", "--as-of"))

noman = tmp / "nodate.tsv"
with open(noman, "w", newline="") as fh:
    fh.write("sequence_id\tcollection_date\tmutations\ns1\t\tN501Y\n")
try:
    g16.resolve_asof(A(as_of=None), str(noman)); check("refuses no-boundary", "no error", "refusal")
except SystemExit:
    check("refuses no-boundary", "refusal", "refusal")

# a real series truncated at a cutoff: the pre-fix behaviour took the last value of the whole series
latest, full, dropped = g16.load_g11_freq_latest(as_of="2022-01-07")
fut, _, _ = g16.load_g11_freq_latest(as_of=None)
check("cutoff is applied", all(not g16.later_than(w, "2022-01-07") for w, _ in latest.values()), True)
check("some mutation is suppressed by the cutoff", len(dropped) > 0, True)
check("full series is wider than truncated", len(fut) >= len(latest), True)
k = "E484A"
check(f"{k} truncation changes the exposed value", latest[k][1] != fut[k][1], True)
check(f"{k} last week respects cutoff", g16.later_than(latest[k][0], "2022-01-07"), False)

# coverage classification + the important one: a mutation only seen after the cutoff must be null
kinds = {m: g16.coverage_of(m, latest, full, "2022-01-07")[0] for m in ("E484A", "ZZZ9Z")}
check("known-by-cutoff -> by_cutoff", kinds["E484A"], "by_cutoff")
check("absent entirely -> not_in_series", kinds["ZZZ9Z"], "not_in_series")
only_future = [m for m in full if m not in latest]
if only_future:
    kk = only_future[0]
    kind, wk, fr = g16.coverage_of(kk, latest, full, "2022-01-07")
    check("future-only mutation -> no_observation_by_cutoff", kind, "no_observation_by_cutoff")
    check("future-only mutation frequency is None, never 0", (wk, fr), (None, None))
    print(f"      (example future-only mutation: {kk})")

# allow_future keeps the old behaviour but is explicit
latest_f, _, dropped_f = g16.load_g11_freq_latest(as_of="2022-01-07", allow_future=True)
check("--allow-future restores the untruncated value", latest_f[k][1] == fut[k][1], True)
check("--allow-future suppresses nothing", len(dropped_f), 0)

print()
print("FAILURES:", fails if fails else "none")
sys.exit(1 if fails else 0)
