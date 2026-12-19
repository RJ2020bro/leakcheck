# LeakCheck

**Question:** how much do common evaluation shortcuts inflate reported EEG decoding accuracy,
especially for low-channel consumer headsets?

Same features, same models; only the train/test split changes:

| Split | What it does | Leaky? |
| --- | --- | --- |
| `window_kfold` | Random folds over overlapping windows, subjects pooled | Yes: windows of one trial in train and test |
| `trial_kfold` | Folds over whole trials, subjects pooled | Partly: shares subject and session state |
| `within_subject_chrono` | Per subject, earlier trials train, later trials test | Honest (within-subject) |
| `leave_subject_out` | Test on people the model never saw | Honest (cross-subject) |

## Audit your own decoder

```bash
pip install -e .            # or: pip install leakcheck-eeg (once published)
leakcheck audit data.npz    # npz with F (features) or X + sfreq, y, trial, optional subject
```

```python
from leakcheck import audit
report = audit(features, labels, trial=trial_ids, subject=subject_ids, model="lda")
print(report.to_markdown())   # verdict, gap with real and shuffled labels, the number to report
```

The CLI exits with code 2 when it finds a leak, so it can gate a CI pipeline.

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
Fill this yourself from the papers' methods sections: it is the research contribution and
must be your own reading.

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

## Your research to-do (the parts judges will ask you about)

- [ ] Write the hypothesis and research plan in your own words (ISEF rules: AI may not write it).
- [ ] Run EEGMMIDB for 20+ subjects and 3 window overlaps (0, 50%, 75%).
- [ ] Add one deep model (EEGNet via braindecode) since leakage hurts flexible models most.
- [ ] Code the 50-paper audit; estimate how many reported results would drop under honest splits.
- [ ] Statistics: paired Wilcoxon across subjects, leaky vs honest.

See `AI_DISCLOSURE.md` before submitting anywhere.
