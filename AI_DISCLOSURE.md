# AI use disclosure

The starter code in `leakcheck/` (data loaders, split definitions, CLI, tests) was generated
with Claude (Anthropic) on 2026-12-18 at the student's request, then reviewed by the student.

Also generated with Claude, at the student's request:
- 2026-12-19: the real-data EEGMMIDB analysis (six splits, shuffled-label control), its figure
  `figures/leakcheck_real_eeg.png` and the results CSVs in `results/eegmmidb_*.csv`.
- 2026-12-19: `leakcheck/audit.py` (the `audit()` API and `leakcheck audit` CLI), `tests/test_audit.py`,
  packaging (`pyproject.toml`), CI and `ROADMAP.md`.
- 2026-12-20: the decoder × window-overlap experiment (`experiments/overlap_decoders.py`), its figure
  `figures/leakcheck_overlap_decoders.png`, the overlap results CSVs and the README section on them.

Under the Regeneron ISEF generative-AI guidance (Society for Science, 2026), AI-written code is
allowed only with disclosure: cite which portions were generated and keep a prompt log.
The research plan, hypothesis, paper audit, analysis, interpretation, abstract and poster must
be the student's own work. Keep this file and the prompt log with your research notebook.
