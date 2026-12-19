"""Splits from most to least leaky, and one shared model so only the split changes."""
from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from leakcheck.data import Windows


def log_bandpower(X: np.ndarray, sfreq: float) -> np.ndarray:
    spec = np.abs(np.fft.rfft(X * np.hanning(X.shape[-1]), axis=-1)) ** 2
    f = np.fft.rfftfreq(X.shape[-1], 1 / sfreq)
    bands = [(4, 8), (8, 13), (13, 20), (20, 30)]
    return np.concatenate([np.log(spec[..., (f >= lo) & (f < hi)].mean(-1) + 1e-30)
                           for lo, hi in bands], axis=-1)


MODELS = {
    "lda": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "rf": lambda: RandomForestClassifier(200, n_jobs=-1, random_state=0),
}
_MODEL = {"name": "lda"}


def model():
    return MODELS[_MODEL["name"]]()


SPLITS = {
    "window_kfold": "Random 5-fold over windows, pooled subjects (leaky: overlapping windows of one trial land in train and test)",
    "trial_kfold": "5-fold over whole trials, pooled subjects (no window leak; subject fingerprints still shared)",
    "within_subject_chrono": "Per subject: first 80% of trials train, last 20% test (honest within-subject)",
    "leave_subject_out": "Train on other subjects, test on an unseen person (honest cross-subject)",
}


def _acc(F, y, tr, te) -> float:
    m = model().fit(F[tr], y[tr])
    return float((m.predict(F[te]) == y[te]).mean())


def run_splits(w: Windows, seed: int = 0, model_name: str = "lda") -> dict[str, float]:
    _MODEL["name"] = model_name
    F = log_bandpower(w.X, w.sfreq)
    y = w.y
    out: dict[str, float] = {}
    kf = KFold(5, shuffle=True, random_state=seed)
    out["window_kfold"] = float(np.mean([_acc(F, y, a, b) for a, b in kf.split(F)]))
    # trial-level folds: stratify unique trials, then expand to windows
    trials = np.unique(w.trial)
    tlab = np.array([y[w.trial == t][0] for t in trials])
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    accs = []
    for a, b in skf.split(trials, tlab):
        accs.append(_acc(F, y, np.isin(w.trial, trials[a]), np.isin(w.trial, trials[b])))
    out["trial_kfold"] = float(np.mean(accs))
    accs = []
    for s in np.unique(w.subject):
        m = w.subject == s
        cut = np.quantile(w.order[m], 0.8)
        tr, te = m & (w.order <= cut), m & (w.order > cut)
        if len(np.unique(y[tr])) == 2 and te.any():
            accs.append(_acc(F, y, tr, te))
    out["within_subject_chrono"] = float(np.mean(accs))
    n_sub = len(np.unique(w.subject))
    gkf = GroupKFold(min(5, n_sub))
    out["leave_subject_out"] = float(np.mean([_acc(F, y, a, b) for a, b in gkf.split(F, y, w.subject)]))
    return out
