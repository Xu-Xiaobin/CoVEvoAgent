#!/usr/bin/env python
"""R9a replay driver (ACP): score the 552 train-era mutations with a cutoff-specific
model (DAPT adapter + v3 SFT head) using the primary protocol (site priors zeroed),
so the emergence replay at each rolling origin carries no label-derived leakage.

Wraps scripts/score_fitness_mutations.py by overriding its module constants.
Usage:
  python3 scripts/r9a_score_fitness_mutations.py \
      --dapt_adapter <cutoff>/dapt/best_adapter \
      --covevo_model_dir <cutoff>/sft \
      --covevo_config configs/covevo_le2021_06.yaml \
      --out_file <cutoff>/mutation_scores_replay.tsv
"""
import argparse, sys
from pathlib import Path
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
from covevoagent.surveillance import score_mutations as sfm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dapt_adapter", required=True)
    ap.add_argument("--covevo_model_dir", required=True)
    ap.add_argument("--covevo_config", required=True)
    ap.add_argument("--out_file", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--zero_priors", action="store_true", default=True)
    ap.add_argument("--label_stats_file", default=None,
                    help="cutoff-specific DMS train TSV used for per-assay label mean/std "
                         "(defaults to the project-wide prepared/dms_v3/dms_v3_train.tsv)")
    ap.add_argument("--limit", type=int, default=0,
                    help="optional: score only the first N mutations (smoke test)")
    ap.add_argument("--work_dir", default=None,
                    help="optional scratch dir (default: a fresh temp dir)")
    args = ap.parse_args()

    sfm.DAPT_ADAPTER = Path(args.dapt_adapter)
    sfm.COVEVO_MODEL_DIR = Path(args.covevo_model_dir)
    sfm.COVEVO_CONFIG = Path(args.covevo_config)
    out = Path(args.out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    # score_fitness_mutations reads train_era_mutations.tsv AND writes mutation_scores.tsv
    # under OUT_DIR -> work in a scratch dir (copy of the mutation list) so the original
    # output/fitness_forecast/mutation_scores.tsv is never touched.
    import shutil, tempfile
    work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="r9a_score_"))
    work.mkdir(parents=True, exist_ok=True)
    src = PROJECT / "output/fitness_forecast/train_era_mutations.tsv"
    lines = src.read_text(encoding="utf-8").splitlines(True)
    if args.limit:
        lines = lines[: args.limit + 1]
    (work / "train_era_mutations.tsv").write_text("".join(lines), encoding="utf-8")
    sfm.OUT_DIR = work

    if args.zero_priors:
        sfm.site_priors = lambda: {}   # no positions -> default zero priors everywhere
    if args.label_stats_file:
        import pandas as pd
        def _label_stats():
            df = pd.read_csv(args.label_stats_file, sep="\t", usecols=["assay_name", "score_raw"], dtype=str)
            out = {}
            for assay, g in df.groupby("assay_name"):
                vals = pd.to_numeric(g["score_raw"], errors="coerce").dropna()
                out[assay] = (float(vals.mean()), float(vals.std()))
            return out
        sfm.label_stats_from_train = _label_stats

    sys.argv = ["score_fitness_mutations.py", "--batch_size", str(args.batch_size)]
    sfm.main()

    produced = work / "mutation_scores.tsv"
    if produced.exists():
        shutil.move(str(produced), str(out))
        print("wrote ->", out, f"({sum(1 for _ in open(out)) - 1} rows)")
    else:
        raise SystemExit(f"scoring produced no output in {work}")
    if not args.work_dir:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
