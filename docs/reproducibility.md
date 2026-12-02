# Reproducing the revised CAADRL results

## Environment and artifacts

The formal neural evaluation uses PyTorch 2.3.0 with CUDA 12.1. The manuscript profiles use an NVIDIA A800. Install a compatible CUDA PyTorch build and Triton for the role construction kernels. The CPU quick start uses the same frozen model and validates feasible Greedy tours.

The two checkpoint hashes in [`weights/policy.json`](../weights/policy.json) identify the shared encoder and insertion head and the role edge readout. The file also records the sampling temperatures, role-separation threshold and evaluation seed. The evaluation entry point verifies checkpoint hashes before inference.

## Cases and decoding

- Nodes use the order `[depot, pickups, matching deliveries]`. PDP80 has 80 customers and 40 pickup–delivery pairs.
- `clustered` draws pickup and delivery coordinates near 0.25 and 0.75, respectively, with standard deviation 0.1 and rejection outside the unit square. `uniform` draws all coordinates uniformly. The depot is uniform for both generators.
- Synthetic test and validation base seeds are 581733 and 481733. The full test cohort is generated before taking any prefix, so case IDs and coordinate hashes are stable across subset sizes.
- The four main sizes have 10,000 cases per distribution. The 100-, 200-, 300- and 500-customer transfer groups have 256 cases each. The distance-only Li & Lim groups contain 56 and 60 instances.
- The Li & Lim evaluation scales both coordinate axes by the same factor for model input and scores tours in the original coordinates. It evaluates the single-vehicle precedence-constrained problem.
- Greedy and both sampled settings share the same encoder and insertion head. S1,280 and S12,800 select from nested candidate pools. The role constructor uses a slot in the existing budget.

Evaluate a synthetic group using the shipped weights.

```bash
python -m caadrl --group uniform-020 --cases 16 --device cpu
python -m caadrl --group clustered-080 --cases 16 --batch 16 --device cuda --sample
```

The CLI reports the resources for the invocation it just ran. Table 4 uses separate timed invocations on matched cases, with batch sizes 1 and 16 in the underlying report. The measures include latency, throughput and peak allocated and reserved GPU memory.

## Fit the request-insertion head

The revision pretrains the encoder on uniform PDP80 for 800 epochs. The fitted insertion head uses a frozen encoder and supervised teacher actions spanning the eight training-size groups. The experiment archive supplies the encoder parent, initialization weights and labels.

```bash
python -m caadrl.fit_unified \
  --parent /path/to/evidence/unified/parents/encoder-parent.pt \
  --initialize /path/to/evidence/unified/parents/head-start.pt \
  --data /path/to/evidence/unified/data \
  --output new-fit --steps 12800 --batch 192
```

Use `python -m caadrl.fit_role_support --help` for the edge readout. The frozen files under `weights/` identify the specific policy used by the verified revision.

## Replay the manuscript tables

Extract `PDTSP-reproduction.zip` from the revision artifact bundle, then run the following from the extracted directory. Its manifest identifies the exact code, checkpoints, routes and reports used by the paper.

```bash
python -m pip install numpy
python scripts/replay_role.py --root . --work rebuilt
```

`--work` names a fresh output directory. Add `--compile` when Tectonic is available to regenerate the manuscript, supplement and response. The replay validates checksums, joins cases by identifier and coordinate hash, checks route feasibility against original coordinates and rebuilds the printed tables. It uses the recorded routes for NCS, N2S, Heter-AM, POMO-PDP, OR-Tools and LKH-3.

| Evidence in the archive | Contents |
| --- | --- |
| `role_revision/verified/published-summary.json` | Verified revised main, transfer and public-instance means |
| `runtime/verified-cost.csv` | Timed batches, throughput and peak memory |
| `runtime/baseline-protocol.json` | Baseline configurations and matching checks |
| `bench_code/` and `unified/` | Run sources, fixed model, data and evaluation receipts |

The original preprint workflow is documented at [its repository snapshot](https://github.com/Botwwt/CluPDTSP/blob/6bc775a421d3bc8bda9847b9edf38a9bc13b57de/docs/reproducibility.md).
