# Reproduce the current CAADRL evaluation

The source is in [`experiments/eight_cluster/`](../experiments/eight_cluster/). The [quickstart](../README.md#quickstart) exercises the same model, generator, and route checks on CPU.

## Environment and baseline sources

Run commands from the repository root. Use a CUDA build of PyTorch for the full runs. The A800 profiles use PyTorch 2.3.0 with CUDA 12.1. The classical measurements use OR-Tools 9.14.6206 and a Linux LKH-3 executable supplied by the user.

```bash
python -m pip install -r experiments/eight_cluster/requirements.txt
python experiments/eight_cluster/fetch_baselines.py upstream
python -m pip install ortools==9.14.6206
```

The fetch command checks out the pinned Heter-AM, POMO, NCS, and N2S revisions from [the adapters' source list](../experiments/eight_cluster/baselines.py) and applies the Heter-AM tuple-indexing compatibility fix used in the experiments. Heter-AM retains its PDP attention. POMO-PDP adds the depot and pickup precedence. NCS and N2S use their native PDTSP operators and the common instance pools.

## Instance pools and training

`benchmark.py` writes coordinates and a SHA-256 manifest for each pool. Generate the main groups `eight-020`, `eight-050`, `eight-080`, `eight-120`, and their `uniform-` counterparts. Each has 409,600 ordered training instances, 128 validation instances, and 10,000 test instances. Each spatial group in the Cluster generator contains both pickups and deliveries.

The manuscript evaluates all five neural methods at 200 epochs of 2,048 instances, using seed 17. For CAADRL, Heter-AM, and POMO-PDP, this corresponds to 800 optimizer updates of 512 instances. NCS and N2S use 250 search steps during training.

```bash
code=experiments/eight_cluster
group=eight-080
python "$code/benchmark.py" "$group" "runs/data/$group"

for method in CAADRL Heter POMO; do
  python "$code/train.py" "$method" "$group" 17 full "runs/data/$group" "runs/train/$group/$method-full-17" --upstream upstream
done
python "$code/train.py" NCS "$group" 17 full "runs/data/$group" "runs/train/$group/NCS-full-17" --upstream upstream --search-epochs 200 --ncs-device-path
python "$code/train.py" N2S "$group" 17 full "runs/data/$group" "runs/train/$group/N2S-full-17" --upstream upstream --search-epochs 200
```

Each completed fit has a `done.json` with the configuration and checkpoint fingerprint. For CAADRL inference, you can also pass `checkpoints/<group>` in place of a training run. Run training in a separate output directory.

## Inference and ablations

Constructors report Greedy, S1,280, and S12,800. Each sampled budget retains the best tour from the smaller budget. NCS and N2S report incumbents after 1,000, 2,000, and 3,000 steps of one trajectory. Align shard starts to multiples of eight for the synthetic batch-eight evaluations.

```bash
python "$code/evaluate.py" evaluate "$group" CAADRL "runs/data/$group" "runs/train/$group/CAADRL-full-17" "runs/evaluate/$group/CAADRL-full-17/0.jsonl.gz" --upstream upstream --start 0 --stop 512
python "$code/evaluate.py" evaluate "$group" NCS "runs/data/$group" "runs/train/$group/NCS-full-17" "runs/evaluate/$group/NCS-full-17/0.jsonl.gz" --upstream upstream --start 0 --stop 512 --budgets 1000 2000 3000 --native-device-path
```

Repeat the ranges to cover each test pool. Write N2S results with the same search budgets and device path. For the component study, train `no-global`, `no-cluster`, `no-refresh`, and `static-mix` in each main group. Evaluate with `--budgets 0 1280 12800` under `runs/evaluate-ablation-s12800/<group>/<method>-<variant>-17/`. The Full row uses the main checkpoint.

## Cross-size transfer and Li & Lim

| Test sets | Generator groups | Frozen checkpoints |
| --- | --- | --- |
| Cluster | `transfer-8-200`, `transfer-8-300`, `transfer-8-500`, `transfer-8-800` | `eight-120` |
| Uniform | `transfer-1-100`, `transfer-1-200`, `transfer-1-300`, `transfer-1-500` | `uniform-120` |
| Li & Lim | `lilim-100` and `lilim-200` | `eight-120` |

Generate 1,024 test instances per synthetic transfer group. For Li & Lim, give `benchmark.py` the public [SINTEF archive](https://www.sintef.no/projectweb/top/pdptw/li-lim-benchmark/) with `--archive`. Each neural method uses its own checkpoint from the indicated training group. The evaluator uses a common coordinate scale for neural inference and scores tours in the original units. Write all neural results under `evaluate-pdp120` for Cluster transfer, `evaluate-uniform-pdp120` for Uniform transfer, and `evaluate` for the public cohorts. For Li & Lim, run the native evaluator without `--native-device-path`.

## Time matching and audit

Use `evaluate.py profile` on the first 32 cases per main cohort to profile batch-one latency, batch-eight throughput, and GPU allocation. Compute the main classical allowance as the mean per-case time of CAADRL-S12,800 in batches of eight on an A800. For transfer and Li & Lim, use the median per-case time from batches of up to eight on an RTX 4080 SUPER and the corresponding frozen PDP120 checkpoint.

The example writes one cohort's allowance and test-pool fingerprint to `runs/calibration.json`. Repeat it for each cohort, setting the checkpoint to the appropriate training group.

```bash
calibration=runs/calibration.json
profile="runs/profile/$group/CAADRL-full-17/0.jsonl.gz"
python "$code/evaluate.py" profile "$group" CAADRL "runs/data/$group" \
  "checkpoints/$group" "$profile" --upstream upstream --start 0 --stop 32
python - "$group" "runs/data/$group/manifest.json" "$profile" "$calibration" <<'PY'
import gzip
import json
import sys
from pathlib import Path
from statistics import fmean, median

group, manifest_path, profile_path, calibration_path = sys.argv[1:]
manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
with gzip.open(profile_path, "rt", encoding="utf-8") as stream:
    per_case = [
        row["seconds"] / row["batch_size"]
        for row in map(json.loads, stream)
        if row["budget"] == 12800 and row["batch_limit"] == 8
    ]
aggregate = median if group.startswith(("transfer-", "lilim-")) else fmean
asset = "public.npz" if group.startswith("lilim-") else "test.npy"
path = Path(calibration_path)
entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
entries[group] = {
    "classical_wall_seconds": aggregate(per_case),
    "test_sha256": manifest["sha256"][asset],
    "authorized_test_cases": manifest["examples"]["test"],
}
path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
PY
```

`matched_time.py` runs the classical solvers on Linux, including initialization in the runtime. It verifies the best tour available within the allowance and retains the first solver-native feasible return for cases requiring extra time.

```bash
python "$code/matched_time.py" OR-Tools "$group" "runs/data/$group" "runs/classical-matched/$group/OR-Tools/0.jsonl.gz" "$calibration" --start 0 --stop 512 --workers 1
python "$code/matched_time.py" LKH-3 "$group" "runs/data/$group" "runs/classical-matched/$group/LKH-3/0.jsonl.gz" "$calibration" --start 0 --stop 512 --workers 1 --binary /path/to/LKH
```

Store neural profiles under `profile` and classical profiles under `profile-classical`. Profiles use `--start 0 --stop 32`. For NCS and N2S, pass `--budgets 1000 2000 3000` to the native profiling command. For classical profiles pass `--profile` with one worker. The publication audit checks route validity, pairing, checkpoint and test hashes, timing, and coverage.

```bash
python "$code/audit_publication.py" runs "$calibration" runs/audit --native-epochs 200 --native-budgets 1000 2000 3000 --sampling-ablation --profile-all-main
```
