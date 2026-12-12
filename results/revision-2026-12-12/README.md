# Verified results

## Manuscript result update

The authors report a mean tour length of **11.740** from a separate CAADRL-S12,800 evaluation on Uniform PDP120. This value appears in the Uniform main table and the Full CAADRL row of the component ablation.

## Audited evaluation

The files below record the earlier evaluation, for which CAADRL-S12,800 has a mean tour length of 11.780210 on Uniform PDP120. The paired counts, timing measurements and checkpoint fingerprints refer to that audited evaluation.

NCS and N2S use the 96-epoch checkpoints and report incumbents at 1,000, 2,000, and 3,000 search steps. Paired neural comparisons use each method's largest reported budget.

- [Verified results](verified-results.json) records route-length means, method rankings, ablations, timing and memory profiles, and the batch-one comparison.
- [Paired results](paired-results.csv) reports paired length differences and counts of shorter, tied, and longer CAADRL tours.
- [Classical timing](classical-timing.csv) records allowances, elapsed times, and on-time coverage.
- [Calibration](calibration.json) identifies timing cohorts, checkpoint fingerprints, and test-pool fingerprints.
- [Batch-one pairs](singleton-paired.csv) gives the per-instance results for the single-instance comparison.

The [reproduction guide](../../docs/reproducibility.md) gives the generation, training, decoding, and audit commands.
