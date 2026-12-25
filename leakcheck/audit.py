"""Audit any windowed EEG/biosignal dataset for evaluation leakage.

    from leakcheck import audit
    report = audit(features, y, trial=trial_ids, subject=subject_ids)
    print(report.to_markdown())

The audit compares the accuracy of a random split over windows with a split over whole
trials, then repeats both with trial-level shuffled labels. If the gap survives with shuffled
labels, it comes from windows of one trial landing in both train and test, not from signal.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

from leakcheck.evaluate import MODELS


def _make(model):
    """A fresh estimator: a named model, or a clone of any sklearn estimator."""
    return MODELS[model]() if isinstance(model, str) else clone(model)


def _cv(F, y, folds, model, hits=None) -> float:
    accs = []
    for tr, te in folds:
        m = _make(model).fit(F[tr], y[tr])
        ok = m.predict(F[te]) == y[te]
        if hits is not None:
            hits[te] = ok
        accs.append(float(ok.mean()))
    return float(np.mean(accs))


def _trial_bootstrap(per_window, trial, n_boot, rng, level=0.95):
    """Percentile CI of a per-window score's mean, resampling whole trials (windows of a trial
    are not independent, so resampling windows would make the interval too narrow)."""
    ids, inv = np.unique(trial, return_inverse=True)
    sums = np.bincount(inv, weights=per_window.astype(float))
    cnts = np.bincount(inv)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        stats[b] = sums[pick].sum() / cnts[pick].sum()
    a = (1 - level) / 2
    return float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))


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
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    p_value: float | None = None
    n_permutations: int = 0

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
        extra = []
        if "honest" in self.ci:
            lo, hi = self.ci["honest"]
            extra.append(f"95% CI (trial bootstrap): {lo:.3f} to {hi:.3f}.")
        if "window_gap" in self.ci:
            lo, hi = self.ci["window_gap"]
            extra.append(f"Window-split inflation 95% CI: {lo:+.3f} to {hi:+.3f}.")
        if self.p_value is not None:
            extra.append(f"Permutation p-value vs chance ({self.n_permutations} trial-level shuffles): "
                         f"{self.p_value:.4f}.")
        return "\n".join([head, "", *rows, "", verdict,
                          f"Report this accuracy: **{self.honest_accuracy:.3f}**.", *extra, *self.notes])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ci"] = {k: list(v) for k, v in self.ci.items()}
        d.update(window_gap=self.window_gap, shuffled_gap=self.shuffled_gap,
                 leak_detected=self.leak_detected, honest_accuracy=self.honest_accuracy)
        return d

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), **kw)


def audit(F: np.ndarray, y: np.ndarray, *, trial: np.ndarray, subject: np.ndarray | None = None,
          model="lda", k: int = 5, seed: int = 0, n_boot: int = 0,
          n_permutations: int = 0) -> AuditReport:
    """F: (n_windows, n_features); y, trial, subject: one entry per window.

    model: a name from MODELS or any sklearn estimator (it is cloned for every fold).
    n_boot: if > 0, add trial-bootstrap 95% CIs for the honest accuracy and the window gap.
    n_permutations: if > 0, shuffle labels across whole trials that many times and report a
    permutation p-value for the honest accuracy being above chance.
    """
    F, y, trial = np.asarray(F, float), np.asarray(y), np.asarray(trial)
    if F.ndim != 2 or not (len(F) == len(y) == len(trial)):
        raise ValueError("F must be 2-D and y/trial must have one entry per row of F")
    if subject is not None:
        subject = np.asarray(subject)
        trial = np.array([f"{s}|{t}" for s, t in zip(subject, trial)])  # trial ids per subject
    for t in np.unique(trial):
        if len(np.unique(y[trial == t])) != 1:
            raise ValueError(f"trial {t!r} has more than one label")
    if isinstance(model, str):
        if model not in MODELS:
            raise ValueError(f"model must be one of {sorted(MODELS)} or an sklearn estimator")
    elif not (hasattr(model, "fit") and hasattr(model, "predict")):
        raise ValueError("model must be a name or an estimator with fit and predict")
    rng = np.random.default_rng(seed)

    hits = {key: np.zeros(len(F), bool) for key in ("random_windows", "whole_trials", "leave_subjects_out")}

    def run(yy, keep=False, only=None) -> dict[str, float]:
        h = (lambda key: hits[key]) if keep else (lambda key: None)
        out = {}
        if only in (None, "random_windows"):
            out["random_windows"] = _cv(F, yy, KFold(k, shuffle=True, random_state=seed).split(F), model,
                                        h("random_windows"))
        if only in (None, "whole_trials"):
            out["whole_trials"] = _cv(F, yy, _trial_folds(yy, trial, k, seed), model, h("whole_trials"))
        if subject is not None and len(np.unique(subject)) >= 2 and only in (None, "leave_subjects_out"):
            g = GroupKFold(int(min(k, len(np.unique(subject)))))
            out["leave_subjects_out"] = _cv(F, yy, g.split(F, yy, subject), model, h("leave_subjects_out"))
        return out

    acc = run(y, keep=True)
    shuf = run(_shuffle_by_trial(y, trial, rng))
    honest_key = "leave_subjects_out" if "leave_subjects_out" in acc else "whole_trials"
    ci, p_value = {}, None
    if n_boot > 0:
        brng = np.random.default_rng(seed + 1)
        # resample the unit the honest split holds out: people for leave-subjects-out, trials otherwise
        unit = subject if honest_key == "leave_subjects_out" else trial
        ci["honest"] = _trial_bootstrap(hits[honest_key], unit, n_boot, brng)
        gap = hits["random_windows"].astype(float) - hits["whole_trials"].astype(float)
        lo, hi = _trial_bootstrap(gap + 1.0, trial, n_boot, brng)  # shift keeps weights non-negative
        ci["window_gap"] = (lo - 1.0, hi - 1.0)
    if n_permutations > 0:
        prng = np.random.default_rng(seed + 2)
        null = [run(_shuffle_by_trial(y, trial, prng), only=honest_key)[honest_key]
                for _ in range(n_permutations)]
        p_value = float((1 + sum(v >= acc[honest_key] for v in null)) / (n_permutations + 1))
    _, counts = np.unique(y, return_counts=True)
    notes = []
    if len(np.unique(trial)) == len(F):
        notes.append("Each trial has one window, so random-window and whole-trial splits are the same.")
    name = model if isinstance(model, str) else " > ".join(
        type(st).__name__ for _, st in getattr(model, "steps", [(None, model)]))
    return AuditReport(model=name, n_windows=len(F), n_trials=len(np.unique(trial)),
                       n_subjects=None if subject is None else len(np.unique(subject)),
                       chance=float(counts.max() / counts.sum()), accuracy=acc, shuffled=shuf,
                       notes=notes, ci=ci, p_value=p_value, n_permutations=n_permutations)
