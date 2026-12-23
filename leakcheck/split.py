"""Check a cross-validation split for leakage before training anything, and a split that cannot leak.

`inspect_split` takes any scikit-learn style splitter (anything with `.split`) or a list of (train, test) index
pairs, and reports, fold by fold, how many test windows share a trial with the training set, overlap a training
window in time, or come from a person the model was trained on. No model is fitted, so it runs in milliseconds and
can sit in a test suite or a pre-submission check. `audit()` answers how much the leak inflates accuracy;
`inspect_split` answers whether there is one at all, and where.

`PurgedTrialSplit` is a drop-in splitter: whole trials go to one side, and training windows closer than `gap`
samples to any test window in the same recording are dropped (the "purging" used for time series in finance,
López de Prado 2018), so neither shared trials nor overlapping samples can carry over.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _overlaps(train_idx, test_idx, recording, start, stop, gap=0):
    """Boolean per test window: does any training window in the same recording come within `gap` samples?"""
    hit = np.zeros(len(test_idx), bool)
    rec_tr, rec_te = recording[train_idx], recording[test_idx]
    for r in np.unique(rec_te):
        tr = train_idx[rec_tr == r]
        if not len(tr):
            continue
        sel = np.flatnonzero(rec_te == r)
        te = test_idx[sel]
        order = np.argsort(start[tr])
        s_tr, e_tr = start[tr][order], stop[tr][order]
        emax = np.maximum.accumulate(e_tr)          # latest end among windows starting at or before each one
        # a test window [a, b) is touched if some train window starts before b + gap and ends after a - gap
        k = np.searchsorted(s_tr, stop[te] + gap, side="left") - 1
        ok = k >= 0
        hit[sel[ok]] = emax[k[ok]] > start[te][ok] - gap
    return hit


@dataclass
class SplitReport:
    folds: list[dict] = field(default_factory=list)

    @property
    def shared_trial(self) -> float:
        return float(np.mean([f["shared_trial"] for f in self.folds]))

    @property
    def time_overlap(self) -> float | None:
        v = [f["time_overlap"] for f in self.folds if f["time_overlap"] is not None]
        return float(np.mean(v)) if v else None

    @property
    def shared_subject(self) -> float | None:
        v = [f["shared_subject"] for f in self.folds if f["shared_subject"] is not None]
        return float(np.mean(v)) if v else None

    @property
    def verdict(self) -> str:
        if self.shared_trial > 0 or (self.time_overlap or 0) > 0:
            return "LEAKS: test windows share trials or samples with training windows"
        if (self.shared_subject or 0) > 0:
            return "within-person: no shared trials or samples, but test people are also in training"
        return "clean: no shared trials, samples or people"

    @property
    def leaks(self) -> bool:
        return self.verdict.startswith("LEAKS")

    def to_markdown(self) -> str:
        pct = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"
        rows = ["| Fold | Train | Test | Test windows sharing a trial | Overlapping in time | From a training person |",
                "|---|---|---|---|---|---|"]
        for i, f in enumerate(self.folds):
            rows.append(f"| {i + 1} | {f['n_train']} | {f['n_test']} | {pct(f['shared_trial'])} | "
                        f"{pct(f['time_overlap'])} | {pct(f['shared_subject'])} |")
        return f"**{self.verdict}**\n\n" + "\n".join(rows)


def inspect_split(cv, n_or_X, y=None, *, trial, subject=None, recording=None, start=None, stop=None,
                  groups=None, gap: int = 0) -> SplitReport:
    """cv: splitter with .split(X, y, groups) or a list of (train, test). trial: id per window. Optional subject;
    recording/start/stop (sample indices of each window in its recording) enable the time-overlap check."""
    n = n_or_X if isinstance(n_or_X, (int, np.integer)) else len(n_or_X)
    X = np.zeros((n, 1)) if isinstance(n_or_X, (int, np.integer)) else n_or_X
    trial = np.asarray(trial)
    subject = None if subject is None else np.asarray(subject)
    timed = start is not None and stop is not None
    if timed:
        recording = np.zeros(n, int) if recording is None else np.asarray(recording)
        start, stop = np.asarray(start), np.asarray(stop)
    splits = cv.split(X, y, groups) if hasattr(cv, "split") else cv
    rep = SplitReport()
    for tr, te in splits:
        tr, te = np.asarray(tr), np.asarray(te)
        rep.folds.append({
            "n_train": len(tr), "n_test": len(te),
            "shared_trial": float(np.isin(trial[te], trial[tr]).mean()),
            "time_overlap": float(_overlaps(tr, te, recording, start, stop, gap).mean()) if timed else None,
            "shared_subject": None if subject is None else float(np.isin(subject[te], subject[tr]).mean()),
        })
    return rep


class PurgedTrialSplit:
    """K folds over whole trials; training windows within `gap` samples of a test window (same recording) are
    purged. `split(X, y, groups=trial)`; pass recording/start/stop at construction to enable purging."""

    def __init__(self, n_splits: int = 5, *, recording=None, start=None, stop=None, gap: int = 0,
                 shuffle: bool = True, seed: int = 0) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits, self.gap, self.shuffle, self.seed = n_splits, gap, shuffle, seed
        self.recording = None if recording is None else np.asarray(recording)
        self.start = None if start is None else np.asarray(start)
        self.stop = None if stop is None else np.asarray(stop)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("pass groups=trial ids")
        groups = np.asarray(groups)
        ids = np.unique(groups)
        if self.shuffle:
            ids = np.random.default_rng(self.seed).permutation(ids)
        fold_of = {g: i % self.n_splits for i, g in enumerate(ids)}
        f = np.array([fold_of[g] for g in groups])
        timed = self.start is not None and self.stop is not None
        rec = self.recording if self.recording is not None else np.zeros(len(groups), int)
        for k in range(self.n_splits):
            te = np.flatnonzero(f == k)
            tr = np.flatnonzero(f != k)
            if timed:
                # purge: drop training windows that come within `gap` of a test window
                bad = _overlaps(te, tr, rec, self.start, self.stop, self.gap)
                tr = tr[~bad]
            yield tr, te
