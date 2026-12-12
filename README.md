# CAADRL for Pickup and Delivery

Wentao Wang, Lifeng Han, and Guangyu Zou

Code for **Cluster-Aware Attention-Based Deep Reinforcement Learning for Pickup and Delivery Problems**.

[Preprint](https://arxiv.org/abs/2603.10053) · [Quickstart](#quickstart) · [Reproduction guide](docs/reproducibility.md) · [Benchmark results](#benchmarks) · [Citation](#citation)

CAADRL builds precedence-feasible tours one customer at a time. A spatial-affinity encoder combines global and cluster attention. A shared feasible frontier tells both decoder pointers which pickups and deliveries are available around each candidate. The policy is trained end to end with multi-start POMO.

## Installation

Use Python 3.11 or newer. The benchmark runs require a CUDA build of PyTorch. The quickstart runs on CPU.

```bash
git clone --depth 1 https://github.com/Botwwt/CluPDTSP.git
cd CluPDTSP
python -m pip install -r experiments/eight_cluster/requirements.txt
```

## Quickstart

Generate eight Cluster PDP20 training cases and four test cases, train a small CAADRL run, and evaluate Greedy and two nested sample budgets.

```bash
code=experiments/eight_cluster
python "$code/benchmark.py" eight-020 runs/demo/data --train-count 8 --test-count 4
python "$code/train.py" CAADRL eight-020 17 full runs/demo/data runs/demo/fit \
  --upstream upstream --device cpu --smoke
python "$code/evaluate.py" evaluate eight-020 CAADRL runs/demo/data runs/demo/fit \
  runs/demo/routes.jsonl.gz --upstream upstream --device cpu --start 0 --stop 4 \
  --budgets 0 8 16 --smoke
```

The output records case fingerprints, closed tours, and lengths. The evaluator checks customer visits, pickup precedence, depot return, and the ordering of the nested incumbents.

## Benchmarks

CAADRL-S12,800 mean tour length on 10,000 common instances per cohort. Sizes count customers and exclude the depot.

| Distribution | PDP20 | PDP50 | PDP80 | PDP120 |
| --- | ---: | ---: | ---: | ---: |
| Cluster | 3.356 | 4.488 | 5.345 | 6.367 |
| Uniform | 4.629 | 7.283 | 9.365 | 11.780 |

The [verified release](results/revision-2026-12-12/) covers CAADRL, Heter-AM, POMO-PDP, NCS, N2S, OR-Tools, and LKH-3. It includes the two main distributions, cross-size transfer, the Li & Lim benchmark, ablations, runtime, memory, and paired comparisons. The NCS and N2S results use 1,000, 2,000, and 3,000 search steps. The [reproduction guide](docs/reproducibility.md) gives the training budgets, checkpoint selection, and timing protocol. The paper's [revision snapshot](https://github.com/Botwwt/CluPDTSP/tree/revision-2026-12-12) fixes the exact source and result record for this release.

## Repository layout

| Path | Contents |
| --- | --- |
| [`experiments/eight_cluster/`](experiments/eight_cluster/) | Current policy, generators, baseline adapters, training, evaluation, and publication audit |
| [`results/revision-2026-12-12/`](results/revision-2026-12-12/) | Verified tables, paired comparisons, and time allowances |
| [`docs/reproducibility.md`](docs/reproducibility.md) | Commands, experiment layout, and source versions |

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

See [LICENSE](LICENSE). The upstream baselines and classical solvers are distributed by their respective authors.
