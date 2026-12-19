import numpy as np
import pytest

from leakcheck import audit
from leakcheck.data import synthetic
from leakcheck.evaluate import log_bandpower


def _w(effect, seed):
    w = synthetic(n_subjects=6, trials_per_class=10, effect=effect, seed=seed)
    return log_bandpower(w.X, w.sfreq), w


def test_audit_flags_leak_on_null_data():
    F, w = _w(0.0, 1)
    rep = audit(F, w.y, trial=w.trial, subject=w.subject, model="knn")
    assert rep.leak_detected
    assert abs(rep.honest_accuracy - 0.5) < 0.15
    assert "LEAK DETECTED" in rep.to_markdown()


def test_audit_reports_real_effect_honestly():
    F, w = _w(0.6, 2)
    rep = audit(F, w.y, trial=w.trial, subject=w.subject)
    assert rep.honest_accuracy > 0.65
    assert rep.shuffled["whole_trials"] < 0.65


def test_audit_validates_inputs():
    F = np.zeros((4, 2))
    with pytest.raises(ValueError):
        audit(F, np.array([0, 1, 0, 1]), trial=np.array([0, 0, 1, 1]))  # trial with two labels
    with pytest.raises(ValueError):
        audit(F, np.array([0, 0, 1]), trial=np.array([0, 1, 2]))


def test_cli_audit_exit_code(tmp_path):
    import subprocess
    import sys

    F, w = _w(0.0, 3)
    p = tmp_path / "d.npz"
    np.savez(p, F=F, y=w.y, trial=w.trial, subject=w.subject)
    r = subprocess.run([sys.executable, "-m", "leakcheck", "audit", str(p), "--model", "knn"],
                       capture_output=True, text=True, check=False)
    assert r.returncode in (0, 2), r.stderr
    assert "LeakCheck audit" in r.stdout
