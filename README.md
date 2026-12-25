# LeakCheck

[![CI](https://github.com/RJ2020bro/leakcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/RJ2020bro/leakcheck/actions/workflows/ci.yml) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

**Question:** how much do common evaluation shortcuts inflate reported EEG decoding accuracy,
especially for low-channel consumer headsets?

Same features, same models; only the train/test split changes:

| Split | What it does | Leaky? |
| --- | --- | --- |
| `window_kfold` | Random folds over overlapping windows, subjects pooled | Yes: windows of one trial in train and test |
| `trial_kfold` | Folds over whole trials, subjects pooled | Partly: shares subject and session state |
| `within_subject_chrono` | Per subject, earlier trials train, later trials test | Honest (within-subject) |
| `leave_subject_out` | Test on people the model never saw | Honest (cross-subject) |

## Auditing a decoder

```bash
pip install -e .            # or: pip install leakcheck-eeg (once published)
leakcheck audit data.npz    # npz with F (features) or X + sfreq, y, trial, optional subject
```

```python
from leakcheck import audit
report = audit(features, labels, trial=trial_ids, subject=subject_ids, model="lda")
print(report.to_markdown())   # verdict, gap with real and shuffled labels, the number to report
# optional: 95% CIs that resample whole trials (or people), and a permutation p-value
report = audit(features, labels, trial=trial_ids, subject=subject_ids, n_boot=1000, n_permutations=100)
# any sklearn estimator works, and the report can be saved as JSON
report = audit(features, labels, trial=trial_ids, model=my_pipeline)
open("audit.json", "w").write(report.to_json(indent=2))
```

The CLI exits with code 2 when it finds a leak, so it can gate a CI pipeline.

## Checking a split before training (v0.3)

`audit()` measures how much a leak inflates accuracy, which means training models. Usually the first question is
simpler: does this split leak at all? `inspect_split` answers that from the indices alone, for any scikit-learn
splitter, in milliseconds, so it can run as a unit test on every commit:

```python
from sklearn.model_selection import KFold
from leakcheck import PurgedTrialSplit, inspect_split

rep = inspect_split(KFold(5, shuffle=True), len(X), trial=trial, subject=subject,
                    recording=recording, start=start, stop=stop)   # sample index of each window
assert not rep.leaks, rep.to_markdown()

cv = PurgedTrialSplit(5, recording=recording, start=start, stop=stop)   # drop-in replacement
cross_val_score(clf, X, y, cv=cv, groups=trial)
```

The report says, fold by fold, what share of test windows share a trial with training, overlap a training window
in time, or come from a person the model trained on. `PurgedTrialSplit` keeps whole trials together and also drops
training windows that touch a test window in time, which matters when trials are recorded back to back.

`experiments/split_check_bench.py`, null synthetic EEG (no class signal, so the true accuracy is 50%), random forest,
5,200 windows at 75% overlap, 5 seeds:

| | Random-window KFold | PurgedTrialSplit |
|---|---|---|
| `inspect_split` verdict | LEAKS (every seed) | clean (every seed) |
| Accuracy on pure noise | 59.7% | 48.1% |

`inspect_split` takes 3.0 ms per split; `audit()` on the same data takes 0.16 s.

## Run

```bash
pip install numpy scikit-learn mne
python -m leakcheck --data synthetic --effect 0.0   # null data: any accuracy above 50% is leakage
python -m leakcheck --data eegbci --subjects 1-20   # PhysioNet EEGMMIDB, C3/Cz/C4, left vs right imagery
```

First sanity result (synthetic, no true class effect, 2 seeds): random forest scores 0.59 with
`window_kfold` but 0.50 with `leave_subject_out`. That 9-point gap is pure leakage.

## Paper audit

`audit/paper_audit.csv` is the coding sheet for 50 consumer-EEG decoding papers. For each paper,
record the split, window overlap, whether subjects are held out, and the reported accuracy.
Each row is coded by hand from the paper's methods section.

## Real-data result (PhysioNet EEGMMIDB, 105 people)

![leakcheck](figures/leakcheck_real_eeg.png)

Left vs right motor imagery, C3/Cz/C4, log mu/beta power, 11 overlapping windows per trial
(51,766 windows, 4,706 trials). Shrinkage LDA and random forest.

| Split | LDA | Random forest |
|---|---|---|
| per person, random windows (leaky) | 0.580 | 0.588 |
| pooled, random windows (leaky) | 0.541 | 0.548 |
| pooled, whole trials | 0.539 | 0.527 |
| per person, train runs 1-2, test run 3 | 0.546 | 0.525 |
| leave people out | 0.540 | 0.525 |
| per person, whole trials | 0.531 | 0.521 |

**Shuffled-label control** (each trial gets a random label, so there is nothing real to learn):
per-person random windows still score 0.583 (LDA) / 0.589 (RF) vs 0.541 / 0.530 for whole trials.
The window-vs-trial gap is 0.042 / 0.059 with shuffled labels and 0.050 / 0.066 with real ones,
positive in 102-104 of 105 people (Wilcoxon p < 1e-17). So almost all of the "per person, random
windows" advantage is leakage, not brain signal.

Honest caveats: these simple 3-channel features decode motor imagery only a few points above
chance under every honest split; shuffled whole-trial scores sit slightly above 0.5 because of
per-person class imbalance (report majority-class rate as chance). A stronger decoder (CSP,
EEGNet, more channels) is the next test: does the leak shrink or grow? Data: `results/eegmmidb_*.csv`.

## Does the leak grow with stronger decoders and more overlap? (2026-12-20)

![leak vs overlap](figures/leakcheck_overlap_decoders.png)

Same 105 people, 1 s windows at six overlaps (0 to 87.5%), three decoders (log band power + LDA,
CSP + LDA, Riemannian tangent space + logistic regression). Inflation = per-person random-window
accuracy minus whole-trial accuracy, mean over people with 95% intervals across people.

| Overlap | Band power (real / shuffled) | CSP + LDA (real / shuffled) | Riemannian (real / shuffled) |
|---|---|---|---|
| 0% | 0.005 / 0.006 | 0.009 / 0.014 | 0.012 / 0.010 |
| 25% | 0.007 / 0.011 | 0.024 / 0.032 | 0.023 / 0.032 |
| 50% | 0.019 / 0.023 | 0.040 / 0.047 | 0.035 / 0.048 |
| 62.5% | 0.024 / 0.027 | 0.040 / 0.051 | 0.047 / 0.059 |
| 75% | 0.041 / 0.041 | 0.051 / 0.062 | 0.055 / 0.070 |
| 87.5% | 0.051 / 0.060 | 0.059 / 0.077 | 0.065 / 0.086 |

Two findings. (1) The leak is driven by window overlap: with no overlap the inflation is about one
point for every decoder; it climbs steadily to 5 to 9 points at 87.5% overlap. (2) Stronger decoders
leak more: CSP and Riemannian inflate accuracy more than band power at every overlap from 25% up.
The inflation is as large or larger with shuffled labels, so it is memorised trial identity, not
brain signal. Honest whole-trial accuracy is 0.57-0.58 for CSP and Riemannian and 0.53 for band
power at every overlap. Data: `results/eegmmidb_overlap_decoders_per_person.csv` (every person,
decoder, overlap and label condition), summary `results/leakcheck_overlap_decoders_summary.csv`,
code `experiments/overlap_decoders.py`. EEGNet is still to test.

## Reporting checklist

[REPORTING-CHECKLIST.md](REPORTING-CHECKLIST.md): six yes/no questions for anyone reporting or judging an EEG decoding result.

## Open work

- [x] EEGMMIDB, 105 subjects, six window overlaps (0 to 87.5%), three decoders.
- [x] Deep model: EEGNet on 40 people, 87.5% overlap, 1 s windows. Random-window split 60.6%, whole-trial split 52.7% (gap 7.8 points, p = 4e-10); shuffled labels give the same gap (8.5 points). The most flexible model leaks the most.
- [ ] Code the 50-paper audit; estimate how many reported results would drop under honest splits.
- [ ] Statistics: paired Wilcoxon across subjects, leaky vs honest.

## Data and code availability
All code is in this repository under the MIT licence. The EEG comes from public datasets (PhysioNet EEGMMIDB and the
other open datasets named in each section) and is downloaded by the experiment scripts, not stored here. Per-person
result files are in `results/`; `experiments/overlap_decoders.py` and `experiments/multitask.py` regenerate them, and
`tests/test_headline.py` checks the headline figures against them.

## Limitations

- The decoders tested are classical (band power, CSP, Riemannian) plus one EEGNet run. Other deep models may leak more or less.
- Most results use few channels and motor imagery. Inflation depends on the task, the window length and the overlap, so audit your own pipeline rather than reuse these numbers.
- LeakCheck finds leakage from overlapping windows and trials split across train and test. It does not detect every kind of leakage, such as preprocessing fitted on the full dataset.
- Reported values are means over people; individual people vary widely.
