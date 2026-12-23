import numpy as np
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut

from leakcheck import PurgedTrialSplit, inspect_split
from leakcheck.split import _overlaps


def _layout(n_trials=20, per=7, win=100, step=25, trial_gap=400):
    trial = np.repeat(np.arange(n_trials), per)
    start = trial * (per * step + win + trial_gap) + np.tile(np.arange(per) * step, n_trials)
    return trial, start, start + win


def test_random_window_kfold_is_flagged():
    trial, start, stop = _layout()
    rep = inspect_split(KFold(5, shuffle=True, random_state=0), len(trial), trial=trial, start=start, stop=stop)
    assert rep.leaks and rep.shared_trial > 0.9 and rep.time_overlap > 0.9


def test_group_kfold_by_trial_is_clean_in_time_when_trials_are_apart():
    trial, start, stop = _layout()
    rep = inspect_split(GroupKFold(5), len(trial), groups=trial, trial=trial, start=start, stop=stop)
    assert not rep.leaks and rep.shared_trial == 0 and rep.time_overlap == 0


def test_back_to_back_trials_still_touch_without_purging():
    trial, start, stop = _layout(trial_gap=-50)   # consecutive trials overlap by 50 samples
    rep = inspect_split(GroupKFold(5), len(trial), groups=trial, trial=trial, start=start, stop=stop)
    assert rep.shared_trial == 0 and rep.time_overlap > 0
    rep2 = inspect_split(PurgedTrialSplit(5, start=start, stop=stop), len(trial), groups=trial, trial=trial,
                         start=start, stop=stop)
    assert not rep2.leaks


def test_subject_holdout_is_reported_clean():
    trial, start, stop = _layout()
    subject = trial // 5
    rec = subject
    rep = inspect_split(LeaveOneGroupOut(), len(trial), groups=subject, trial=trial, subject=subject,
                        recording=rec, start=start, stop=stop)
    assert rep.verdict.startswith("clean")
    assert "Fold" in rep.to_markdown()


def test_overlap_matches_brute_force():
    rng = np.random.default_rng(0)
    start = rng.integers(0, 5000, 300); stop = start + rng.integers(10, 200, 300)
    rec = rng.integers(0, 3, 300)
    idx = rng.permutation(300); tr, te = idx[:200], idx[200:]
    fast = _overlaps(tr, te, rec, start, stop, gap=5)
    slow = np.array([any(rec[j] == rec[i] and start[j] < stop[i] + 5 and stop[j] > start[i] - 5 for j in tr) for i in te])
    assert np.array_equal(fast, slow)
