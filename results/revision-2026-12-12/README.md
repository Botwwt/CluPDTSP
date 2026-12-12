# Manuscript evaluation

The manuscript reports a mean tour length of **11.740** for CAADRL-S12,800 on Uniform PDP120.
All five neural methods are evaluated at epoch 200. NCS and N2S report incumbents at
1,000, 2,000, and 3,000 search steps.

- [CAADRL inference weights](../../checkpoints/) cover the eight main training cohorts.
- [Reproduction guide](../../docs/reproducibility.md) gives training, evaluation, and audit commands.
- [Matched-time settings](calibration.json) gives the per-instance classical allowance,
  eligible case count, and test-pool fingerprint for each cohort.
