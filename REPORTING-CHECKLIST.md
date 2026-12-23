# EEG decoding: a one-page reporting checklist

For student research fairs, student journals and anyone reviewing an EEG decoding result. Each item is a yes or no. A result that cannot answer all six should not be compared with one that can.

1. **Split unit.** Were training and test sets split by whole trial, by session or by person? Not by window. If windows from one trial appear on both sides, the accuracy is inflated.
2. **Window overlap.** What was the overlap between neighbouring windows, in percent? Report it even when it is zero.
3. **Shuffled-label control.** Was the full pipeline rerun with the trial labels shuffled? The result should sit at chance. If it does not, the pipeline is leaking. In our tests a leaky split reached 96.8% on shuffled labels.
4. **Block design.** Were the conditions recorded in separate continuous blocks? If so, a decoder can learn the block (drift, electrode settling, time of day) instead of the condition. Interleaved trials, or a split that keeps each block whole, avoid this.
5. **Chance level and its spread.** What accuracy would guessing give with this many test trials, and how far can chance wander at that sample size? Report the per-person spread, not only the mean.
6. **Preprocessing fitted on training data only.** Were filters, normalisation, channel selection and feature scaling fitted on the training set alone?

The `leakcheck audit` command runs items 1 and 3 automatically and exits with code 2 when it finds a leak.

Source of the numbers: the LeakCheck overview and the ICDM Teen manuscript (581 person-task datasets, 161 people, seven tasks).
