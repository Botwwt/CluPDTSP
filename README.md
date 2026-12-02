# CAADRL for Pickup and Delivery

**Cluster-Aware Attention-Based Deep Reinforcement Learning for Pickup and Delivery Problems**

Wentao Wang, Lifeng Han, and Guangyu Zou · [arXiv preprint](https://arxiv.org/abs/2603.10053)

CAADRL constructs a single depot-closed tour that visits each pickup before its paired delivery. This repository includes the revised model, which combines a role-aware encoder with shared request insertion. The sampler can replace an existing candidate with a route joining the two role paths on spatially separated instances.

## Quick start

The evaluation entry point uses the frozen checkpoints in [`weights/`](weights/) and generates the same seeded synthetic instances as the revision. Run the following from a Bash shell.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Botwwt/CluPDTSP.git
cd CluPDTSP
python -m pip install -r requirements-final.txt
python -m caadrl --group clustered-010 --cases 4 --device cpu
```

Use Python 3.11 or newer. For GPU evaluation, install a CUDA build of PyTorch. The role construction kernels for larger clustered instances use Triton on Linux.

```bash
python -m caadrl --group clustered-010 --cases 2 --batch 2 --device cuda --sample --output routes.jsonl
```

Each route record carries the case ID, coordinate hash, budget, node order and double-precision Euclidean length. The entry point checks depot closure, coverage and pickup precedence before writing results. `--sample` evaluates both sample budgets from one pool, retaining the Greedy incumbent.

## Revised results

Mean tour lengths over 10,000 test instances per group. Sizes count customers, excluding the depot. S1,280 and S12,800 denote complete sampled candidates in addition to Greedy.

| Distribution | Customers | Greedy | S1,280 | S12,800 |
| --- | ---: | ---: | ---: | ---: |
| Clustered | 10 | 2.409 | 2.395 | 2.395 |
| Clustered | 20 | 2.939 | 2.880 | 2.880 |
| Clustered | 40 | 3.777 | 3.628 | 3.628 |
| Clustered | 80 | 5.058 | 4.752 | 4.749 |
| Uniform | 10 | 3.425 | 3.342 | 3.342 |
| Uniform | 20 | 4.880 | 4.579 | 4.577 |
| Uniform | 40 | 6.932 | 6.246 | 6.224 |
| Uniform | 80 | 9.752 | 8.708 | 8.607 |

The [result CSV](results/revised-manuscript.csv) also includes synthetic size transfer and the distance-only Li & Lim evaluation. The [runtime CSV](results/revised-runtime.csv) includes batch size, latency, throughput and peak GPU memory.

## Training and reproducibility

See [Reproducibility](docs/reproducibility.md) for the input format, case seeds, fitting commands, archived route checks and runtime protocol.

| Path | Contents |
| --- | --- |
| [`caadrl/`](caadrl/) | Revised encoder, pair head, candidate construction and evaluation |
| [`weights/`](weights/) | Frozen checkpoint, role readout and fixed sampling policy |
| [`results/revised-manuscript.csv`](results/revised-manuscript.csv) | Verified tour lengths for the revised manuscript |

The original gated-decoder preprint implementation and experimental artifacts are recorded at [the preprint snapshot](https://github.com/Botwwt/CluPDTSP/tree/6bc775a421d3bc8bda9847b9edf38a9bc13b57de).

## Citation

```bibtex
@misc{wang2026clusteraware,
  title         = {Cluster-Aware Attention-Based Deep Reinforcement Learning for Pickup and Delivery Problems},
  author        = {Wang, Wentao and Han, Lifeng and Zou, Guangyu},
  year          = {2026},
  eprint        = {2603.10053},
  archivePrefix = {arXiv}
}
```

## License

See [LICENSE](LICENSE). Third-party code retains the license shipped with its source.
