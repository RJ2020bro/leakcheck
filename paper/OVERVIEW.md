# Window overlap inflates EEG decoding accuracy, and stronger decoders inflate it more

**Ryan Jian** · Troy High School, Fullerton, CA · NeuroTendrils (student-led BCI nonprofit)
Research overview, December 2026. Code: github.com/RJ2020bro/leakcheck

## Summary

A common shortcut in EEG decoding is to cut each trial into overlapping windows and then split the *windows*, not the trials, into training and test sets. Neighbouring windows share most of their samples, so the model is tested on data it has nearly seen. This project measures how much accuracy that shortcut adds, on real EEG from 105 people.

Three results:

1. **The gain is leakage, not signal.** With the trial labels shuffled at random, so there is nothing real to learn, the leaky split still beats an honest split by the same margin.
2. **It grows with overlap.** Inflation rises from about 1 point at 0% overlap to 5–7 points at 87.5% overlap.
3. **Stronger decoders leak more.** CSP and Riemannian decoders gain more from the leak than a simple band-power decoder, starting from as little as 25% overlap. Upgrading a decoder and seeing accuracy rise can be a measurement of the leak.

The check is released as a Python function and a command-line tool so anyone can run the shuffled-label control on their own pipeline.

## 1. Why this matters

Data leakage, where test information reaches training, is a known problem in machine learning ([Kaufman et al. 2012](https://doi.org/10.1145/2382577.2382579)). It is especially easy to commit with time-series data, where samples close in time are correlated ([Saeb et al. 2017](https://doi.org/10.1093/gigascience/gix019)). In EEG, recording order and block design have been shown to inflate classification results ([Li et al. 2021](https://doi.org/10.1109/tpami.2020.2973153)), and small test sets add wide error bars on top ([Varoquaux 2018](https://doi.org/10.1016/j.neuroimage.2017.06.061)). Benchmarks like MOABB fix splits for this reason ([Jayaram & Barachant 2018](https://doi.org/10.1088/1741-2552/aadea0)).

What is missing is a number: how much accuracy does window-level splitting add, how does it depend on overlap, and does it depend on the decoder? Student and applied BCI projects, where accuracy differences of a few points are reported as results, need that number.

The cost of getting this wrong falls on patients. A decoder that looks 5 points better in a leaky test can be chosen over one that actually works better, and for someone using a BCI to communicate or control a wheelchair, a few points is the difference between a usable system and a frustrating one. A one-line check that anyone can run before publishing is cheaper than a field that has to unlearn inflated results later.

## 2. Setup

![Two ways to split](figures/leakcheck_fig1_splits.png)

**Figure 1. Two ways to split the same data.** Left: windows are assigned to folds at random, so overlapping neighbours of a test window sit in training. Right: every window of a test trial is held out together.

**Data.** PhysioNet EEG Motor Movement/Imagery Dataset ([Goldberger et al. 2000](https://doi.org/10.1161/01.cir.101.23.e215)): 105 people, imagined left- vs right-hand movement, channels C3, Cz and C4, 4,706 trials.

**Decoders** (from simple to strong, all standard in BCI work; [Lotte et al. 2018](https://doi.org/10.1088/1741-2552/aab2f2)):

- log band power (mu and beta bands) + linear discriminant analysis (LDA);
- common spatial patterns (CSP) + LDA ([Ramoser et al. 2000](https://doi.org/10.1109/86.895946));
- Riemannian tangent space + logistic regression ([Barachant et al. 2012](https://doi.org/10.1109/tbme.2011.2172210)).

**Measurement.** For each person, accuracy is estimated twice by cross-validation within that person: once with random windows (leaky) and once with whole trials (honest). **Inflation** is leaky minus honest. Windows are 1 s long, at six overlaps from 0% to 87.5%.

**Control.** The whole procedure is repeated with each trial's label replaced at random. Any inflation that survives this has nothing to do with the brain.

**Statistics.** Means across the 105 people, with 95% confidence intervals across people.

## 3. Results

**First check (band power, 11 overlapping windows per trial).** Random-window splits report 0.580 (LDA) and 0.588 (random forest) accuracy. Whole-trial splits report 0.531 and 0.521. With shuffled labels the random-window split still scores 0.583 and 0.589, and the gap to whole trials stays (0.042 and 0.059). The advantage is leakage.

![Inflation vs overlap](figures/leakcheck_fig2_overlap_decoders.png)

**Figure 2. Accuracy inflation against window overlap**, for three decoders. **(a)** Real labels. **(b)** Shuffled labels. Error bars are 95% confidence intervals across 105 people. Inflation rises with overlap for every decoder, and is as large or larger with shuffled labels.

| Overlap | Band power + LDA | CSP + LDA | Riemannian |
|---|---|---|---|
| 0% | 0.005 ± 0.008 | 0.009 ± 0.008 | 0.012 ± 0.008 |
| 25% | 0.007 ± 0.007 | 0.024 ± 0.007 | 0.023 ± 0.008 |
| 50% | 0.019 ± 0.006 | 0.040 ± 0.007 | 0.035 ± 0.007 |
| 62.5% | 0.024 ± 0.006 | 0.040 ± 0.008 | 0.047 ± 0.008 |
| 75% | 0.041 ± 0.005 | 0.051 ± 0.008 | 0.055 ± 0.007 |
| 87.5% | 0.051 ± 0.005 | 0.059 ± 0.008 | 0.065 ± 0.008 |

*Table 1. Inflation with real labels (accuracy points as fractions; mean ± 95% CI half-width). With shuffled labels, inflation at 87.5% overlap is 0.060 to 0.086.*

**Finding 1: overlap drives the leak.** At 0% overlap the inflation is about one point or less. For band power its interval includes zero. For CSP and Riemannian it is small but reliably above zero, so even non-overlapping windows from the same trial are not completely safe for strong decoders.

**Finding 2: stronger decoders exploit more of it.** At 25% overlap band power inflates by 0.007 while CSP and Riemannian inflate by 0.024 and 0.023, with intervals that do not overlap. The gap persists at every higher overlap. A likely reason: spatial-covariance methods capture each trial's particular state very well, which is exactly what lets them recognize a near-copy of a training window.

**Finding 3: none of it is brain signal.** Shuffled-label inflation is as large or larger at every setting. The honest whole-trial accuracy does not change with overlap (about 0.57–0.58 for CSP and Riemannian and 0.53 for band power).

![Per person](figures/leakcheck_fig3_per_person.png)

**Figure 3. Every person, CSP at 87.5% overlap.** Each dot is one person: honest accuracy across, leaky accuracy up. Above the diagonal means the leaky split reported more. **(a)** Real labels: 104 of 105 people are above the line (median gap 0.05). **(b)** Shuffled labels: also 104 of 105 (median gap 0.074). The leak is not driven by a few outliers.

## 4. The tool

`leakcheck` wraps this into one call. Given a dataset and a pipeline, `audit()` runs the leaky and honest splits with real and shuffled labels and reports a verdict, the gap, and the number that should be reported. The same check is available from the command line.

## 5. Limitations

- One dataset, one task, three channels. The accuracies are modest, as expected for three channels.
- Within-person cross-validation only. Cross-person and cross-session splits leak in other ways not measured here.
- No deep-learning decoder yet. EEGNet is the next test, and the capacity trend predicts it will leak more.
- The mechanism for Finding 2 is a hypothesis, not a measured result.

## 6. Next steps

1. **Deep decoders** (EEGNet) to test whether the capacity trend continues.
2. **More datasets** from MOABB, including other paradigms (P300, SSVEP).
3. **A literature audit**: estimate what fraction of published student and applied BCI results used window-level splits, and what the corrected accuracy would be.
4. **A short reporting checklist** (split unit, overlap, shuffled-label control) for student research fairs and journals.

## Code and data

Code, per-person results for every decoder, overlap and label condition, and an AI-assistance disclosure (`AI_DISCLOSURE.md`) are in the repository.

## References

Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012). Multiclass brain–computer interface classification by Riemannian geometry. *IEEE Transactions on Biomedical Engineering, 59*(4), 920–928. https://doi.org/10.1109/tbme.2011.2172210

Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation, 101*(23), e215–e220. https://doi.org/10.1161/01.cir.101.23.e215

Jayaram, V., & Barachant, A. (2018). MOABB: Trustworthy algorithm benchmarking for BCIs. *Journal of Neural Engineering, 15*(6), 066011. https://doi.org/10.1088/1741-2552/aadea0

Kaufman, S., Rosset, S., & Perlich, C. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), 15. https://doi.org/10.1145/2382577.2382579

Li, R., et al. (2021). The perils and pitfalls of block design for EEG classification experiments. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 43*(1), 316–333. https://doi.org/10.1109/tpami.2020.2973153

Lotte, F., et al. (2018). A review of classification algorithms for EEG-based brain–computer interfaces: A 10 year update. *Journal of Neural Engineering, 15*(3), 031005. https://doi.org/10.1088/1741-2552/aab2f2

Ramoser, H., Müller-Gerking, J., & Pfurtscheller, G. (2000). Optimal spatial filtering of single trial EEG during imagined hand movement. *IEEE Transactions on Rehabilitation Engineering, 8*(4), 441–446. https://doi.org/10.1109/86.895946

Saeb, S., et al. (2017). The need to approximate the use-case in clinical machine learning. *GigaScience, 6*(5), 1–9. https://doi.org/10.1093/gigascience/gix019

Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage, 180*, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061
