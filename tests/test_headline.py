"""The README's headline numbers, recomputed from the committed result files (no EEG download).

Regenerate the files with experiments/overlap_decoders.py (EEGMMIDB) and experiments/multitask.py (seven tasks).
"""
import csv
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with open(R / name, newline="") as f:
        return list(csv.DictReader(f))


def test_overlap_summary_matches_per_person_file():
    acc = defaultdict(list)
    for r in rows("eegmmidb_overlap_decoders_per_person.csv"):
        acc[(r["labels"], r["decoder"], float(r["ov"]))].append(float(r["gap"]))
    for r in rows("leakcheck_overlap_decoders_summary.csv"):
        g = acc[(r["labels"], r["decoder"], float(r["ov"]))]
        assert len(g) == int(r["count"]) == 105
        assert abs(sum(g) / len(g) - float(r["mean"])) < 1e-9


def test_stronger_decoders_leak_more_at_high_overlap():
    m = {(r["labels"], r["decoder"], float(r["ov"])): float(r["mean"]) for r in rows("leakcheck_overlap_decoders_summary.csv")}
    bp, csp, rie = (m[("real", d, 87.5)] for d in ("band power + LDA", "CSP + LDA", "Riemannian tangent space"))
    assert bp < csp < rie
    assert round(100 * rie, 1) == 6.5


def test_seven_task_headline():
    s = rows("leakcheck_multitask_summary.csv")
    real = [r for r in s if r["labels"] == "real" and r["overlap"] == "87.5%"]
    assert len(real) == 14                                   # 7 tasks x 2 decoders
    assert all(float(r["p"]) <= 1e-4 for r in real)          # every pair inflated, p <= 1e-4
    assert round(100 * max(float(r["inflation"]) for r in real), 1) == 7.6


def test_shuffled_labels_on_block_design_task():
    s = rows("leakcheck_multitask_summary.csv")
    r = next(r for r in s if r["labels"] == "shuffled" and r["overlap"] == "87.5%"
             and r["task"].startswith("EEGMAT") and r["decoder"] == "Riemannian")
    assert round(100 * float(r["leaky"]), 1) == 96.8
    assert round(100 * float(r["honest"]), 1) == 49.7
