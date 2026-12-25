# LeakCheck roadmap: 100 steps to an industry-grade tool and a paper

Checked items are done.

## A. Science (Sigma Xi, JEI, NHSJS)
- [x] 1. Synthetic null experiment
- [x] 2. Real EEGMMIDB, 105 people, six splits, two models
- [x] 3. Trial-level shuffled-label control
- [x] 4. Per-person paired test (Wilcoxon), 104/105 people show the gap
- [x] 5. Publication figure (sci-core style)
- [x] 6. Stronger decoders: CSP+LDA, Riemannian, EEGNet. Does the leak grow with model capacity? (yes for CSP/Riemannian; EEGNet still open)
- [x] 7. Window overlap sweep (0, 25, 50, 62.5, 75, 87.5%) vs inflation
- [ ] 8. Window length sweep (0.5 to 4 s)
- [ ] 9. Second dataset: BCI Competition IV 2a
- [ ] 10. Third dataset: an emotion EEG set (DEAP/SEED access permitting)
- [ ] 11. Non-EEG check: ECG or EMG windows
- [ ] 12. Effect size with bootstrap 95% CIs on every number (library ready: `audit(..., n_boot=1000)`; still to rerun on the paper results)
- [ ] 13. Multiple shuffles (≥100) for a proper permutation p-value (library ready: `audit(..., n_permutations=100)`; still to rerun on the paper results)
- [ ] 14. Paper audit: code 50+ published papers for split type (audit/paper_audit.csv)
- [ ] 15. Estimate how many reported accuracies would drop below a clinical bar
- [ ] 16. Preregister the hypotheses (OSF) before the paper audit
- [ ] 17. Methods write-up (student-written)
- [ ] 18. Sigma Xi abstract (student-written)
- [ ] 19. Poster with the two-panel figure
- [ ] 20. Submit to JEI or NHSJS

## B. Library API
- [x] 21. `audit()` API with real and shuffled labels
- [x] 22. Markdown report with a verdict and the number to report
- [x] 23. Input validation (one label per trial, shapes)
- [ ] 24. `TrialKFold` and `LeaveSubjectOut` splitters (sklearn compatible)
- [x] 25. Accept any sklearn estimator, not only named models
- [ ] 26. Accept raw `mne.Epochs` directly
- [ ] 27. Multi-class and regression targets
- [ ] 28. Time-series split check (train past, test future)
- [ ] 29. Detect duplicate or near-duplicate windows (hash and correlation)
- [ ] 30. Detect normalization fit on the full dataset (preprocessing leak)
- [ ] 31. Detect feature selection before splitting
- [ ] 32. Detect subject identity leakage (re-ID check, links to NeuroGuard)
- [x] 33. JSON report output
- [ ] 34. HTML report with figures
- [ ] 35. Parallel CV (joblib) with progress
- [ ] 36. Deterministic seeds everywhere and recorded in the report
- [ ] 37. Typed public API (py.typed, mypy clean)
- [ ] 38. Stable 1.0 API with deprecation policy
- [ ] 39. Plugin hook for custom split strategies
- [ ] 40. Confidence intervals in the report

## C. CLI and integrations
- [x] 41. `leakcheck audit data.npz` with CI-friendly exit codes
- [ ] 42. Read CSV, Parquet, EDF and BIDS
- [ ] 43. GitHub Action: `uses: neurotendrils/leakcheck-action`
- [ ] 44. pre-commit hook for notebooks
- [ ] 45. Jupyter widget showing the gap
- [ ] 46. MOABB integration (benchmark all MOABB datasets)
- [ ] 47. Braindecode integration
- [ ] 48. NeuroTendrils Suite integration (calibration report uses whole-trial CV)
- [ ] 49. Web demo (Pyodide) to audit an uploaded file in the browser
- [ ] 50. VS Code task template

## D. Quality and testing
- [x] 51. Unit tests for the splits and audit
- [x] 52. CLI test
- [x] 53. CI on Python 3.10, 3.12 and 3.13
- [x] 54. Ruff lint in CI
- [ ] 55. Coverage ≥ 90% with a CI gate
- [ ] 56. Property-based tests (hypothesis) for the splitters
- [ ] 57. Regression test pinned to the EEGMMIDB numbers (cached features)
- [ ] 58. Windows and macOS CI runners
- [ ] 59. Benchmark suite (time vs n_windows)
- [ ] 60. Mutation testing on the audit logic

## E. Packaging and release
- [x] 61. pyproject.toml with a console script
- [x] 62. .gitignore
- [x] 63. LICENSE (MIT)
- [ ] 64. Publish to PyPI as `leakcheck-eeg` (trusted publishing)
- [ ] 65. conda-forge recipe
- [ ] 66. Semantic versioning and CHANGELOG.md
- [ ] 67. Release workflow with signed artifacts
- [ ] 68. Zenodo DOI per release
- [x] 69. CITATION.cff
- [ ] 70. Docker image for reproducibility

## F. Documentation
- [x] 71. README quick start for the library and CLI
- [ ] 72. Docs site (MkDocs) with API reference
- [ ] 73. Tutorial notebook: auditing a public dataset end to end
- [ ] 74. "Leakage patterns in EEG" explainer with diagrams
- [ ] 75. FAQ for reviewers and journal editors
- [ ] 76. Reproduce-the-paper script (one command)
- [ ] 77. Architecture notes for contributors
- [ ] 78. CONTRIBUTING.md and issue templates
- [ ] 79. Code of conduct
- [ ] 80. Example gallery (5 datasets)

## G. Community and impact
- [ ] 81. Post the results to r/BCI and the OpenBCI forum
- [ ] 82. Email 10 BCI labs offering a free audit
- [ ] 83. Talk at a NeuroTendrils chapter meeting
- [ ] 84. Lightning talk at the BCI Society or Neural Interfaces
- [ ] 85. Blog post with the figure
- [ ] 86. Badge for repos that pass ("LeakCheck: honest splits")
- [ ] 87. Track downloads and stars monthly
- [ ] 88. Collect user feedback issues
- [ ] 89. Find a university co-mentor for the paper
- [ ] 90. Partner with a journal on a reviewer checklist

## H. Responsible research
- [x] 91. AI disclosure kept current
- [ ] 92. Prompt log attached to the research notebook
- [ ] 93. Data provenance file (dataset versions, licenses)
- [ ] 94. Limitations section: weak features, one dataset so far
- [ ] 95. Avoid overclaiming: separate "leak exists" from "papers are wrong"
- [ ] 96. Share code and data openly with the paper
- [ ] 97. Independent re-run by a chapter member
- [ ] 98. Pre-submission review by a mentor
- [ ] 99. Response-to-reviewers template
- [ ] 100. v1.0: PyPI release, docs site, paper submitted
