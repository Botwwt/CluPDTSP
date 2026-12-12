"""Immutable, shared coordinate pools for the from-scratch PDP campaign."""

import argparse
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from time import sleep

import numpy as np

from cohorts import Cohort, mixed_cases
from instances import generate, instance_hash, lilim_cases


TRAIN_EXAMPLES = 409_600
VALIDATION_EXAMPLES = 128
TEST_EXAMPLES = 10_000
BLOCK = 2_048
MAIN_SIZES = (20, 50, 80, 120)
MAIN = tuple(
    [f"eight-{size:03d}" for size in MAIN_SIZES]
    + [f"uniform-{size:03d}" for size in MAIN_SIZES]
)
TRANSFER = (
    *(f"transfer-8-{size:03d}" for size in (200, 300, 500, 800)),
    *(f"transfer-1-{size:03d}" for size in (100, 200, 300, 500)),
)
TRANSFER_EXAMPLES = 1024
CLUSTER_TRANSFER_TRAINING = "eight-120"
CLUSTER_TRANSFER_RESULTS = "evaluate-pdp120"
PUBLIC = {"lilim-100": 56, "lilim-200": 60}
BASELINES = ("Heter", "POMO", "NCS", "N2S")
CONSTRUCTORS = ("CAADRL", "Heter", "POMO")
CLASSICAL = ("OR-Tools", "LKH-3")
REFERENCE_DIRECTORY = "classical-convergence"
CLUSTER_REFERENCE_DIRECTORY = "classical-equal-time"
ABLATION = ("full", "no-global", "no-cluster", "no-refresh", "static-mix")
ARCHITECTURE_DIAGNOSTICS = ("unbiased-attention", "fixed-frontier", "cluster-residual")
MODEL_VARIANTS = (*ABLATION, *ARCHITECTURE_DIAGNOSTICS, "affinity-gated")
SEEDS = (17, 29, 43)
CONSTRUCTOR_BUDGETS = (0, 1280, 12800)
SEARCH_BUDGETS = (1000, 2000, 3000)
CAMPAIGN_SEED = 39086241


def clustered(group):
    return group.startswith(("eight-", "transfer-8-"))


def specification(group):
    parts = group.split("-")
    size = int(parts[-1])
    if parts[0] == "eight":
        return size, "mixed", 8
    if parts[0] == "transfer":
        clusters = int(parts[1])
        return size, "uniform" if clusters == 1 else "mixed", clusters
    return size, parts[0], 2 if parts[0] == "clustered" else 1


def sample(group, split, count, block=0):
    size, layout, clusters = specification(group)
    split_index = {"train": 0, "validation": 1, "test": 2}[split]
    layout_index = {"uniform": 0, "clustered": 1, "mixed": 2}[layout]
    domain = int(group.startswith("transfer"))
    rng = np.random.default_rng([CAMPAIGN_SEED, split_index, domain, layout_index, size, clusters, block])
    if layout == "mixed":
        spec = Cohort(group, size, clusters, layout)
        return mixed_cases(rng, spec, count, min_per_role=2 if size >= 4 * clusters else 1)
    xy = generate(rng, count, size, layout)
    truth = np.zeros((count, size), dtype=np.int16)
    if layout == "clustered":
        truth[:, size // 2:] = 1
    return xy, truth


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save_json(path, record):
    partial = path.with_suffix(path.suffix + ".pending")
    partial.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def save_array(path, array):
    partial = path.with_suffix(".pending.npy")
    np.save(partial, array, allow_pickle=False)
    partial.replace(path)


def make_pool(group, root, train_count=TRAIN_EXAMPLES, test_count=None):
    size, layout, clusters = specification(group)
    training = group in MAIN
    if test_count is None:
        test_count = TEST_EXAMPLES if training else TRANSFER_EXAMPLES
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    values = dict(group=group, size=size, layout=layout, clusters=clusters, campaign_seed=CAMPAIGN_SEED,
                  examples={"test": test_count}, sha256={})
    if training:
        partial = root / "train.pending.npy"
        coordinates = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32,
                                                shape=(train_count, size + 1, 2))
        for block, offset in enumerate(range(0, train_count, BLOCK)):
            batch, _ = sample(group, "train", min(BLOCK, train_count - offset), block)
            coordinates[offset:offset + len(batch)] = batch
        coordinates.flush()
        del coordinates
        partial.replace(root / "train.npy")
        validation, _ = sample(group, "validation", VALIDATION_EXAMPLES)
        save_array(root / "validation.npy", validation)
        values["examples"].update(train=train_count, validation=len(validation))
    test, labels = sample(group, "test", test_count)
    save_array(root / "test.npy", test)
    save_array(root / "test-truth.npy", labels)
    values["sha256"] = {p.name: digest(p) for p in sorted(root.glob("*.npy"))}
    values["first_test_case_sha256"] = instance_hash(test[0])
    save_json(manifest, values)
    print(json.dumps(values, allow_nan=False), flush=True)


def make_public(group, root, archive):
    cases = lilim_cases(archive, group)
    if len(cases) != PUBLIC[group]:
        raise ValueError(f"Unexpected number of public cases: {len(cases)}")
    root.mkdir(parents=True, exist_ok=True)
    path = root / "public.npz"
    temporary = root / "public.pending.npz"
    np.savez(temporary, **{f"case_{i:05d}": case.xy for i, case in enumerate(cases)})
    temporary.replace(path)
    values = dict(group=group, examples={"test": len(cases)}, sha256={path.name: digest(path)},
                  archive_sha256=digest(archive),
                  cases=[dict(source_id=case.case_id, node_ids=case.node_ids) for case in cases])
    save_json(root / "manifest.json", values)
    print(json.dumps({key: value for key, value in values.items() if key != "cases"}), flush=True)


def verified_contents(path, expected):
    for delay in (1, 2, 4, 8, 0):
        contents = path.read_bytes()
        if sha256(contents).hexdigest() == expected:
            return contents
        sleep(delay)
    raise ValueError(f"Test case pool checksum mismatch: {path}")


def load_test(data, group, start, stop):
    manifest = json.loads((data / "manifest.json").read_text("utf-8"))
    if manifest["group"] != group or not 0 <= start < stop <= manifest["examples"]["test"]:
        raise ValueError("Invalid test group or shard")
    asset = "public.npz" if group in PUBLIC else "test.npy"
    contents = verified_contents(data / asset, manifest["sha256"][asset])
    if group in PUBLIC:
        with np.load(BytesIO(contents), allow_pickle=False) as pool:
            return {i: pool[f"case_{i:05d}"] for i in range(start, stop)}, manifest
    pool = np.load(BytesIO(contents), allow_pickle=False)
    return {i: pool[i] for i in range(start, stop)}, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=MAIN + TRANSFER + tuple(PUBLIC))
    parser.add_argument("root", type=Path)
    parser.add_argument("--train-count", type=int, default=TRAIN_EXAMPLES)
    parser.add_argument("--test-count", type=int)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.group in PUBLIC:
        if args.archive is None:
            parser.error("Public instances require their archive")
        make_public(args.group, args.root, args.archive)
    else:
        make_pool(args.group, args.root, args.train_count, args.test_count)


if __name__ == "__main__":
    main()
