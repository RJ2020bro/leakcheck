"""Static split check vs retraining audit, and PurgedTrialSplit vs random-window KFold, on null synthetic EEG.

    python experiments/split_check_bench.py
With effect=0 there is no class signal, so any accuracy above 50% is leakage.
"""
import time

import numpy as np
from sklearn.model_selection import KFold, cross_val_score

from leakcheck import PurgedTrialSplit, audit, inspect_split
from leakcheck.data import synthetic
from leakcheck.evaluate import MODELS, log_bandpower

accs = {"kfold": [], "purged": []}
t_inspect, t_audit = [], []
for seed in range(5):
    w = synthetic(n_subjects=10, trials_per_class=20, effect=0.0, seed=seed)
    win = w.X.shape[-1]; step = max(1, int(win * 0.25))
    k = np.concatenate([np.arange((w.trial == t).sum()) for t in np.unique(w.trial)])
    start = w.trial * 10_000 + k * step; stop = start + win
    F = log_bandpower(w.X, w.sfreq)
    kf = KFold(5, shuffle=True, random_state=seed)
    pts = PurgedTrialSplit(5, recording=w.subject, start=start, stop=stop, seed=seed)
    t0 = time.perf_counter()
    rep_k = inspect_split(kf, len(F), trial=w.trial, subject=w.subject, recording=w.subject, start=start, stop=stop)
    rep_p = inspect_split(pts, len(F), groups=w.trial, trial=w.trial, subject=w.subject, recording=w.subject,
                          start=start, stop=stop)
    t_inspect.append((time.perf_counter() - t0) / 2)
    assert rep_k.leaks and not rep_p.leaks
    t0 = time.perf_counter(); audit(F, w.y, trial=w.trial, subject=w.subject); t_audit.append(time.perf_counter() - t0)
    accs["kfold"].append(cross_val_score(MODELS["rf"](), F, w.y, cv=kf).mean())
    accs["purged"].append(cross_val_score(MODELS["rf"](), F, w.y, cv=pts, groups=w.trial).mean())
print(f"windows per run: {len(F)}")
print(f"inspect_split: {1000 * np.median(t_inspect):.1f} ms per split; audit(): {np.median(t_audit):.2f} s")
print(f"null-data accuracy, random-window KFold: {np.mean(accs['kfold']):.3f}; PurgedTrialSplit: {np.mean(accs['purged']):.3f}")
