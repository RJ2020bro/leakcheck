from leakcheck.data import synthetic
from leakcheck.evaluate import run_splits


def test_leaky_split_beats_honest_split_on_null_data() -> None:
    # No true class effect: honest splits must sit near chance, leaky ones may not.
    res = run_splits(synthetic(n_subjects=6, trials_per_class=10, effect=0.0, seed=1))
    assert abs(res["leave_subject_out"] - 0.5) < 0.12
    assert res["window_kfold"] >= res["leave_subject_out"]


def test_real_effect_is_found_by_every_split() -> None:
    res = run_splits(synthetic(n_subjects=6, trials_per_class=10, effect=0.5, seed=2))
    assert min(res.values()) > 0.6
