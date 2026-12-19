"""Audit any windowed EEG/biosignal dataset for evaluation leakage.

    from leakcheck import audit
    report = audit(features, y, trial=trial_ids, subject=subject_ids)
    print(report.to_markdown())

The audit compares the accuracy of a random split over windows with a split over whole
trials, then repeats both with trial-level shuffled labels. If the gap survives with shuffled
labels, it comes from windows of one trial landing in both train and test, not from signal.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

from leakcheck.evaluate import MODELS


def _cv(F, y, folds, model_name) -> float:
    accs = []
    for tr, te in folds:
        m = MODELS[model_name]().fit(F[tr], y[tr])
        accs.append(float((m.predict(F[te]) == y[te]).mean()))
    return float(np.mean(accs))


def _trial_folds(y, trial, k, seed):
    trials = np.unique(trial)
    tlab = np.array([y[trial == t][0] for t in trials])
    k = int(min(k, np.bincount(np.unique(tlab, return_inverse=True)[1]).min()))
    if k < 2:
        raise ValueError("need at least 2 trials per class for trial-level folds")
    for a, b in StratifiedKFold(k, shuffle=True, random_state=seed).split(trials, tlab):
        yield np.where(np.isin(trial, trials[a]))[0], np.where(np.isin(trial, trials[b]))[0]


def _shuffle_by_trial(y, trial, rng):
    trials, inv = np.unique(trial, return_inverse=True)
    tlab = np.array([y[trial == t][0] for t in trials])
    return rng.permutation(tlab)[inv]


@dataclass
class AuditReport:
    model: str
    n_windows: int
    n_trials: int
    n_subjects: int | None
    chance: float
    accuracy: dict[str, float]
    shuffled: dict[str, float]
    notes: list[str] = field(default_factory=list)

    @property
    def window_gap(self) -> float:
        return self.accuracy["random_windows"] - self.accuracy["whole_trials"]

    @property
    def shuffled_gap(self) -> float:
        return self.shuffled["random_windows"] - self.shuffled["whole_trials"]

    @property
    def leak_detected(self) -> bool:
        # A gap that also appears with meaningless labels is leakage by construction.
        return self.shuffled_gap > 0.02 and self.window_gap > 0.02

    @property
    def honest_accuracy(self) -> float:
        keys = [k for k in ("leave_subjects_out", "whole_trials") if k in self.accuracy]
        return self.accuracy[keys[0]]

    def to_markdown(self) -> str:
        rows = ["| Split | Real labels | Shuffled labels |", "|---|---|---|"]
        for k, v in self.accuracy.items():
            s = self.shuffled.get(k)
            rows.append(f"| {k.replace('_', ' ')} | {v:.3f} | {'' if s is None else f'{s:.3f}'} |")
        verdict = ("**LEAK DETECTED**: random-window splits inflate accuracy by "
                   f"{self.window_gap:+.3f}, and {self.shuffled_gap:+.3f} even with shuffled labels."
                   if self.leak_detected else "No window leakage detected at the 0.02 level.")
        head = (f"LeakCheck audit ({self.model}): {self.n_windows} windows, {self.n_trials} trials"
                + (f", {self.n_subjects} subjects" if self.n_subjects else "")
                + f". Majority-class chance = {self.chance:.3f}.")
        return "\n".join([head, "", *rows, "", verdict,
                          f"Report this accuracy: **{self.honest_accuracy:.3f}**.", *self.notes])


def audit(F: np.ndarray, y: np.ndarray, *, trial: np.ndarray, subject: np.ndarray | None = None,
          model: str = "lda", k: int = 5, seed: int = 0) -> AuditReport:
    """F: (n_windows, n_features); y, trial, subject: one entry per window."""
    F, y, trial = np.asarray(F, float), np.asarray(y), np.asarray(trial)
    if F.ndim != 2 or not (len(F) == len(y) == len(trial)):
        raise ValueError("F must be 2-D and y/trial must have one entry per row of F")
    if subject is not None:
        subject = np.asarray(subject)
        trial = np.array([f"{s}|{t}" for s, t in zip(subject, trial)])  # trial ids per subject
    for t in np.unique(trial):
        if len(np.unique(y[trial == t])) != 1:
            raise ValueError(f"trial {t!r} has more than one label")
    if model not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)}")
    rng = np.random.default_rng(seed)

    def run(yy) -> dict[str, float]:
        out = {"random_windows": _cv(F, yy, KFold(k, shuffle=True, random_state=seed).split(F), model),
               "whole_trials": _cv(F, yy, _trial_folds(yy, trial, k, seed), model)}
        if subject is not None and len(np.unique(subject)) >= 2:
            g = GroupKFold(int(min(k, len(np.unique(subject)))))
            out["leave_subjects_out"] = _cv(F, yy, g.split(F, yy, subject), model)
        return out

    acc = run(y)
    shuf = run(_shuffle_by_trial(y, trial, rng))
    _, counts = np.unique(y, return_counts=True)
    notes = []
    if len(np.unique(trial)) == len(F):
        notes.append("Each trial has one window, so random-window and whole-trial splits are the same.")
    return AuditReport(model=model, n_windows=len(F), n_trials=len(np.unique(trial)),
                       n_subjects=None if subject is None else len(np.unique(subject)),
                       chance=float(counts.max() / counts.sum()), accuracy=acc, shuffled=shuf,
                       notes=notes)
