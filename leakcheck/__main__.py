"""python -m leakcheck --data synthetic|eegbci [--subjects 1-20] [--out results.csv]"""
from __future__ import annotations

import argparse
import csv

from leakcheck.data import eegbci, synthetic
from leakcheck.evaluate import MODELS, SPLITS, run_splits


def main() -> None:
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
