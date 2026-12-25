# Changelog

All notable changes to LeakCheck. Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

- `audit(..., n_boot=N)`: 95% confidence intervals for the honest accuracy and the window-split inflation. The bootstrap resamples whole trials, or people for leave-subjects-out, because windows of one trial are not independent.
- `audit(..., n_permutations=N)`: permutation p-value for the honest accuracy, shuffling labels across whole trials.
- `model=` accepts any sklearn estimator or pipeline (cloned per fold), not only the named models.
- `AuditReport.to_dict()` / `to_json()`, and `leakcheck audit --json --boot --permutations` on the command line. Defaults are unchanged, so published numbers reproduce exactly.
- inspect_split and PurgedTrialSplit: check a split before training; null-data KFold 59.7% vs purged 48.1%.
- Seven-task audit: 581 person-task datasets, 161 people, inflation up to 7.6 points at 87.5% overlap.
- Reporting checklist (REPORTING-CHECKLIST.md).

## [0.3.0] - see git history

The state of the project before this changelog was started. `git log` has the details.
