"""Datasets. Every loader returns windows X (n, ch, samp), labels y, subject ids, trial ids, sfreq.

Windows are cut with overlap from each trial, as many consumer-EEG papers do. The trial id lets
a split keep all windows of one trial together; the subject id lets it hold out whole people.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Windows:
    X: np.ndarray
    y: np.ndarray
    subject: np.ndarray
    trial: np.ndarray
    order: np.ndarray  # trial index within subject, for chronological splits
    sfreq: float


def cut_windows(trials: np.ndarray, win: int, step: int) -> list[np.ndarray]:
    out = []
    for tr in trials:
        for s in range(0, tr.shape[-1] - win + 1, step):
            out.append(tr[:, s:s + win])
    return out


def synthetic(n_subjects: int = 10, trials_per_class: int = 20, effect: float = 0.25,
              subject_spread: float = 1.0, drift: float = 0.6, seed: int = 0,
              sfreq: float = 128.0, trial_s: float = 4.0, win_s: float = 1.0,
              overlap: float = 0.75) -> Windows:
    """Two-class mu-ERD data with per-subject fingerprints and slow within-session drift.

    `effect` is the true class signal; `subject_spread` and `drift` are the nuisance structure
    that leaky splits can exploit. Ground truth is known, so inflation is measurable.
    """
    rng = np.random.default_rng(seed)
    n = int(trial_s * sfreq)
    t = np.arange(n) / sfreq
    win, step = int(win_s * sfreq), max(1, int(win_s * sfreq * (1 - overlap)))
    X, y, subj, trial, order = [], [], [], [], []
    tid = 0
    for s in range(n_subjects):
        alpha_f = 9 + 3 * rng.random()
        base = np.exp(subject_spread * rng.normal(size=2))
        labels = rng.permutation([0] * trials_per_class + [1] * trials_per_class)
        for k, lab in enumerate(labels):
            d = 1 + drift * (k / len(labels) - 0.5)  # slow amplitude drift across the session
            # Drift correlates with time; if class order is unbalanced in time, it leaks.
            amp = base * d
            amp = amp * (1 - effect * np.array([lab == 1, lab == 0]))
            # Each trial has its own state (electrode contact, arousal): shared by all its windows.
            amp = amp * np.exp(0.35 * rng.normal(size=2))
            tr = np.stack([
                a * np.sin(2 * np.pi * alpha_f * t + rng.uniform(0, 6.3)) + 0.8 * rng.normal(size=n)
                for a in amp
            ])
            for w in cut_windows(tr[None], win, step):
                X.append(w); y.append(lab); subj.append(s); trial.append(tid); order.append(k)
            tid += 1
    return Windows(np.asarray(X), np.asarray(y), np.asarray(subj), np.asarray(trial),
                   np.asarray(order), sfreq)


def eegbci(subjects: list[int], win_s: float = 1.0, overlap: float = 0.75) -> Windows:
    """PhysioNet EEG Motor Movement/Imagery (EEGMMIDB): imagined left vs right fist, runs 4/8/12.

    Downloads through MNE on first use (about 2.5 MB per run). C3, Cz, C4 only, to mimic
    low-channel consumer headsets.
    """
    import mne
    from mne.datasets import eegbci as ds

    X, y, subj, trial, order = [], [], [], [], []
    tid = 0
    sfreq = 160.0
    for s in subjects:
        raws = [mne.io.read_raw_edf(f, preload=True, verbose="error")
                for f in ds.load_data(s, [4, 8, 12], update_path=True, verbose="error")]
        raw = mne.concatenate_raws(raws)
        ds.standardize(raw)
        raw.pick(["C3", "Cz", "C4"]).filter(4, 40, verbose="error")
        sfreq = raw.info["sfreq"]
        events, ev_id = mne.events_from_annotations(raw, verbose="error")
        ep = mne.Epochs(raw, events, {"left": ev_id["T1"], "right": ev_id["T2"]},
                        tmin=0.5, tmax=4.0, baseline=None, preload=True, verbose="error")
        data, labs = ep.get_data(), (ep.events[:, 2] == ev_id["T2"]).astype(int)
        win = int(win_s * sfreq)
        step = max(1, int(win * (1 - overlap)))
        for k, (tr, lab) in enumerate(zip(data, labs)):
            for w in cut_windows(tr[None], win, step):
                X.append(w); y.append(lab); subj.append(s); trial.append(tid); order.append(k)
            tid += 1
    return Windows(np.asarray(X), np.asarray(y), np.asarray(subj), np.asarray(trial),
                   np.asarray(order), sfreq)
