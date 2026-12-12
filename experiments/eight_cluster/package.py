"""Seal task lists and executable sources for the independent Slurm stages."""

import argparse
import io
from pathlib import Path
import tarfile
from zipfile import ZipFile

from benchmark import (ABLATION, ARCHITECTURE_DIAGNOSTICS, BASELINES, CLASSICAL, CLUSTER_TRANSFER_TRAINING,
                       CONSTRUCTORS, MAIN, PUBLIC, SEEDS, TEST_EXAMPLES, TRANSFER, TRANSFER_EXAMPLES, clustered, digest)


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
NEURAL = (*CONSTRUCTORS, "NCS", "N2S")


def slices(total, stride):
    return [(start, min(start + stride, total)) for start in range(0, total, stride)]


def task_lists():
    train = [(method, group, 17, "full") for group in MAIN for method in BASELINES]
    train.extend(("CAADRL", group, 17, "full") for group in MAIN)
    train.extend(("CAADRL", group, seed, variant)
                 for group in MAIN if group.startswith("eight-")
                 for seed in SEEDS for variant in ABLATION if (seed, variant) != (17, "full"))
    groups = MAIN + TRANSFER + tuple(PUBLIC)
    totals = {group: TEST_EXAMPLES for group in MAIN} | {group: TRANSFER_EXAMPLES for group in TRANSFER} | PUBLIC
    cluster_transfer = tuple(group for group in TRANSFER if group.startswith("transfer-8-"))
    reference_groups = cluster_transfer + tuple(group for group in groups if group not in cluster_transfer)
    reference_stride = {group: 64 if group.startswith("transfer-8-") else 128 for group in groups if clustered(group)}
    reference_stride["transfer-1-500"] = 64
    classical = [(method, group, start, stop) for group in reference_groups
                 for start, stop in slices(totals[group], reference_stride.get(group, 512)) for method in CLASSICAL]
    evaluate = [(group, group, method, 17, "full", start, stop)
                for group in MAIN for method in NEURAL for start, stop in slices(TEST_EXAMPLES, 512)]
    evaluate.extend((group, CLUSTER_TRANSFER_TRAINING if group.startswith("transfer-8-") else "uniform-080",
                     method, 17, "full", start, stop)
                    for group in TRANSFER for method in NEURAL
                    for start, stop in slices(TRANSFER_EXAMPLES, 64 if group.startswith("transfer-8-") else 256))
    evaluate.extend((group, "eight-120", method, 17, "full", 0, PUBLIC[group]) for group in PUBLIC for method in NEURAL)
    evaluate.extend((group, group, method, seed, variant, start, stop)
                    for method, group, seed, variant in train if (seed, variant) != (17, "full")
                    for start, stop in slices(TEST_EXAMPLES, 2048))
    profile = [(group, group, method, 17, "full", 0, 32)
               for group in ("eight-080", "eight-120", "uniform-080", "uniform-120") for method in NEURAL]
    trial = [(method, "eight-120", 17, "full") for method in NEURAL]
    diagnostics = [("CAADRL", group, 17, variant)
                   for group in ("eight-020", "eight-120") for variant in ARCHITECTURE_DIAGNOSTICS]
    diagnostics.extend(("CAADRL", group, 17, "cluster-residual") for group in ("eight-050", "eight-080"))
    diagnostics.extend(("CAADRL", group, 17, "affinity-gated") for group in ("eight-050", "eight-120"))
    uniform_global = [("CAADRL", group, seed, variant, TEST_EXAMPLES, 512)
                      for group in MAIN if group.startswith("uniform-")
                      for seed in SEEDS for variant in ("full", "no-global")
                      if (seed, variant) != (17, "full")]
    return {"data": [(group,) for group in groups], "classical": classical, "train": train,
            "smoke": trial, "evaluation-smoke": trial,
            "evaluate": evaluate, "profile": profile, "architecture-train": diagnostics,
            "uniform-global": uniform_global}


def preserve_worker_indices(tasks, previous_bundle):
    with tarfile.open(previous_bundle) as previous:
        for stage in ("train", "evaluate", "profile"):
            archived = [tuple(line.decode().rstrip("\r\n").split("\t"))
                        for line in previous.extractfile(f"{stage}.tsv")]
            current = [tuple(map(str, row)) for row in tasks[stage]]
            if stage != "evaluate" and archived != current:
                raise ValueError(f"The active {stage} indices changed")
            indexed = set(archived)
            tasks[stage] = archived + [row for row in current if row not in indexed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("name")
    parser.add_argument("--extend-queue", type=Path)
    args = parser.parse_args()
    tasks = task_lists()
    if args.extend_queue:
        preserve_worker_indices(tasks, args.extend_queue)
    args.output.mkdir(parents=True, exist_ok=True)
    contents = {f"{name}.tsv": "".join("\t".join(map(str, task)) + "\n" for task in rows).encode()
                for name, rows in tasks.items()}
    for path in HERE.glob("*.py"):
        contents[path.name] = path.read_bytes()
    for name in ("instances", "baselines", "construction", "neural", "ncs", "n2s"):
        path = EXPERIMENTS / f"{name}.py"
        contents[path.name] = path.read_bytes()
    contents["cohorts.py"] = (EXPERIMENTS / "multicluster" / "cohorts.py").read_bytes()
    with ZipFile(EXPERIMENTS.parent / "output" / "PDTSP-reproduction.zip") as source:
        for name in ("classical_main", "lkh_reference", "reference"):
            contents[f"{name}.py"] = source.read(f"classical_code/{name}.py")
    path = args.output / f"{args.name}.tar"
    with tarfile.open(path, "w") as archive:
        for name, data in sorted(contents.items()):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    (args.output / f"{args.name}.sha256").write_bytes(f"{digest(path)}  {path.name}\n".encode())
    (args.output / "worker.sh").write_bytes((HERE / "worker.sh").read_bytes().replace(b"\r\n", b"\n"))
    for key, rows in tasks.items():
        print(f"{key} {len(rows)}")


if __name__ == "__main__":
    main()
