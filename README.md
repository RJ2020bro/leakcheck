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

## Your research to-do (the parts judges will ask you about)

- [ ] Write the hypothesis and research plan in your own words (ISEF rules: AI may not write it).
- [ ] Run EEGMMIDB for 20+ subjects and 3 window overlaps (0, 50%, 75%).
- [ ] Add one deep model (EEGNet via braindecode) since leakage hurts flexible models most.
- [ ] Code the 50-paper audit; estimate how many reported results would drop under honest splits.
- [ ] Statistics: paired Wilcoxon across subjects, leaky vs honest.

See `AI_DISCLOSURE.md` before submitting anywhere.
