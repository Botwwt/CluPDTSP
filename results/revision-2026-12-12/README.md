# Verified results

NCS and N2S use the 96-epoch checkpoints and report incumbents at 1,000, 2,000, and 3,000 search steps. Paired neural comparisons use each method's largest reported budget.

- [Verified results](verified-results.json) records route-length means, method rankings, ablations, timing and memory profiles, and the batch-one comparison.
- [Paired results](paired-results.csv) reports paired length differences and counts of shorter, tied, and longer CAADRL tours.
- [Classical timing](classical-timing.csv) records allowances, elapsed times, and on-time coverage.
- [Calibration](calibration.json) identifies timing cohorts, checkpoint fingerprints, and test-pool fingerprints.
- [Batch-one pairs](singleton-paired.csv) gives the per-instance results for the single-instance comparison.

The [reproduction guide](../../docs/reproducibility.md) gives the generation, training, decoding, and audit commands.
