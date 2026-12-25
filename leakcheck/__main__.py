"""python -m leakcheck --data synthetic|eegbci [--subjects 1-20] [--out results.csv]"""
from __future__ import annotations

import argparse
import csv

from leakcheck.data import eegbci, synthetic
from leakcheck.evaluate import MODELS, SPLITS, run_splits


def audit_cli(argv: list[str]) -> None:
    """python -m leakcheck audit data.npz [--model lda] : npz with F (or X + sfreq), y, trial[, subject]"""
    import numpy as np

    from leakcheck.audit import audit
    from leakcheck.evaluate import log_bandpower

    ap = argparse.ArgumentParser(prog="leakcheck audit", description=audit_cli.__doc__)
    ap.add_argument("npz")
    ap.add_argument("--model", default="lda", choices=sorted(MODELS))
    ap.add_argument("--out", default="", help="write the report as Markdown")
    ap.add_argument("--json", default="", help="write the report as JSON")
    ap.add_argument("--boot", type=int, default=0, help="trial-bootstrap resamples for 95%% CIs (e.g. 1000)")
    ap.add_argument("--permutations", type=int, default=0,
                    help="trial-level label shuffles for a permutation p-value (e.g. 100)")
    a = ap.parse_args(argv)
    d = np.load(a.npz, allow_pickle=False)
    F = d["F"] if "F" in d else log_bandpower(d["X"], float(d["sfreq"]))
    rep = audit(F, d["y"], trial=d["trial"], subject=d.get("subject"),
                model=a.model, n_boot=a.boot, n_permutations=a.permutations)
    md = rep.to_markdown()
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(rep.to_json(indent=2) + "\n")
    print(md)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(md + "\n")
    raise SystemExit(2 if rep.leak_detected else 0)


def main() -> None:
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "audit":
        audit_cli(sys.argv[2:])
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", choices=["synthetic", "eegbci"], default="synthetic")
    ap.add_argument("--subjects", default="1-10", help="EEGMMIDB subject range, e.g. 1-20")
    ap.add_argument("--effect", type=float, default=0.25, help="synthetic: true class effect")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", default="lda,knn,rf", help=f"comma list of {sorted(MODELS)}")
    ap.add_argument("--out", default="leakcheck_results.csv")
    a = ap.parse_args()
    rows = []
    for seed in range(a.seeds):
        if a.data == "synthetic":
            w = synthetic(effect=a.effect, seed=seed)
        else:
            lo, hi = (int(x) for x in a.subjects.split("-"))
            w = eegbci(list(range(lo, hi + 1)))
        for mname in a.models.split(","):
            res = run_splits(w, seed=seed, model_name=mname)
            for k, v in res.items():
                rows.append({"data": a.data, "model": mname, "seed": seed, "split": k,
                             "accuracy": round(v, 4)})
        if a.data == "eegbci":
            break  # real data: one pass; seeds only reshuffle folds
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    models = a.models.split(",")
    print(f"{'split':<24}" + "".join(f"{m:>8}" for m in models))
    for k in SPLITS:
        cells = []
        for m in models:
            vals = [r["accuracy"] for r in rows if r["split"] == k and r["model"] == m]
            cells.append(f"{sum(vals) / len(vals):>8.3f}")
        print(f"{k:<24}" + "".join(cells))
    print()
    for k, desc in SPLITS.items():
        print(f"  {k}: {desc}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
