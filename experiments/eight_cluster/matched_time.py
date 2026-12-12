"""Evaluate solver-native incumbents at CAADRL's budget or at the first feasible return."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import gzip
from importlib import import_module
import json
from math import isclose, isfinite
from pathlib import Path
from time import perf_counter

from benchmark import CLASSICAL, PUBLIC, digest, load_test
from classical_main import cpu_name, records
from classical_search import solve_ortools
from classical_time import lkh_until
from instances import instance_hash, valid_length


PROTOCOL = "matched-time-first-feasible-v1"


def check_result(row, xy, seconds):
    if row["wall_budget_seconds"] != seconds or row["incumbent_source"] != "native_tour":
        raise ValueError("Incompatible native solver result")
    stamp = row["best_found_seconds"]
    elapsed = row["end_to_end_seconds"]
    length = valid_length(xy, row["canonical_route"])
    if (not 0 <= stamp <= elapsed or not isfinite(elapsed)
            or not isclose(length, row["length"], rel_tol=1e-12, abs_tol=1e-8)):
        raise ValueError("Invalid classical route or timing")
    first = row.get("first_feasible_seconds")
    if stamp > seconds:
        if first != stamp or row["stop_reason"] != "first_feasible_after_deadline":
            raise ValueError("An extended run must stop at its first feasible route")
    if first is not None and not 0 <= first <= stamp:
        raise ValueError("Invalid first-solution timestamp")
    if row["continued_to_first"] != (stamp > seconds):
        raise ValueError("Incorrect cutoff classification")


def run_case(method, group, seconds, worker_cpu, binary, binary_sha256, profile, source_ids, item):
    index, xy = item
    xy = xy.astype("float64", copy=False)
    import_module("lkh_reference" if method == "LKH-3" else "reference")
    if method == "OR-Tools":
        import_module("ortools.constraint_solver.pywrapcp")
    started = perf_counter()
    if method == "LKH-3":
        row = lkh_until(binary, xy, started, started + seconds, continue_to_first=True)
        row["binary_sha256"] = binary_sha256
    else:
        row = solve_ortools(xy, started, deadline=started + seconds, use_feasible_start=True, continue_to_first=True)
    elapsed = perf_counter() - started
    row.update(group=group, case_id=f"{group}-{index:05d}", method=method,
               instance_sha256=instance_hash(xy), worker_cpu=worker_cpu, protocol=PROTOCOL,
               wall_budget_seconds=seconds, end_to_end_seconds=elapsed, reused=False,
               continued_to_first=row["best_found_seconds"] > seconds)
    if group in PUBLIC:
        row["source_id"] = source_ids[index]
    if profile:
        import resource

        own_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        child_peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        row["peak_process_rss_bytes"] = max(own_peak, child_peak) * 1024
    check_result(row, xy, seconds)
    return index, row


def archived_native(directory, args, coordinates, fingerprints, seconds, binary_sha256):
    if directory is None:
        return {}
    stride = 64 if args.group.startswith("transfer-") else 128
    first = args.start // stride * stride
    retained = {}
    for start in range(first, args.stop, stride):
        path = directory / f"{start}.jsonl.gz"
        if not path.is_file():
            continue
        archive = digest(path)
        for pair in records(path):
            index = int(pair["case_id"].rsplit("-", 1)[-1])
            if index not in coordinates:
                continue
            if (pair["group"], pair["case_id"], pair["instance_sha256"]) != (
                    args.group, f"{args.group}-{index:05d}", fingerprints[index]):
                raise ValueError(f"Archived instance mismatch in {path}")
            for row in pair["results"]:
                if row["method"] != args.method or row.get("incumbent_source") != "native_tour":
                    continue
                if args.method == "LKH-3" and row.get("binary_sha256") != binary_sha256:
                    raise ValueError(f"Archived LKH-3 binary differs in {path}")
                if row["best_found_seconds"] > seconds or index in retained:
                    raise ValueError(f"Invalid archived native incumbent in {path}")
                row.update(group=pair["group"], case_id=pair["case_id"], instance_sha256=pair["instance_sha256"],
                           protocol=PROTOCOL, reused=True, continued_to_first=False, archive_sha256=archive)
                check_result(row, coordinates[index], seconds)
                retained[index] = row
    return retained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=CLASSICAL)
    parser.add_argument("group")
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--archived", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if (args.binary is not None) != (args.method == "LKH-3"):
        parser.error("Provide the LKH-3 binary only for LKH-3")
    if args.profile and (args.workers != 1 or args.archived is not None):
        parser.error("Profiling needs an isolated worker and its own measurements")
    if args.workers < 1:
        parser.error("At least one worker is required")

    coordinates, manifest = load_test(args.data, args.group, args.start, args.stop)
    calibration = json.loads(args.calibration.read_text("utf-8"))[args.group]
    asset = "public.npz" if args.group in PUBLIC else "test.npy"
    seconds = calibration["classical_wall_seconds"]
    if (calibration["test_sha256"] != manifest["sha256"][asset]
            or args.stop > calibration["authorized_test_cases"] or not isfinite(seconds) or seconds <= 0):
        raise ValueError("The shared test pool and time allowance do not match")
    binary_sha256 = digest(args.binary) if args.binary is not None else None
    fingerprints = {i: instance_hash(xy) for i, xy in coordinates.items()}
    source_ids = {i: case["source_id"] for i, case in enumerate(manifest.get("cases", ()))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    journal = args.output.with_suffix(".journal")

    def check_rows(path, *, partial=False):
        scores = {}
        for row in records(path, allow_trailing=partial):
            index = int(row["case_id"].rsplit("-", 1)[-1])
            if index in scores or index not in fingerprints:
                raise ValueError(f"Duplicate or unexpected result in {path}")
            if (row["protocol"], row["method"], row["group"], row["case_id"], row["instance_sha256"]) != (
                    PROTOCOL, args.method, args.group, f"{args.group}-{index:05d}", fingerprints[index]):
                raise ValueError(f"Incompatible result in {path}")
            if args.group in PUBLIC and row["source_id"] != source_ids[index]:
                raise ValueError(f"Incompatible public case ID in {path}")
            if args.profile and row["peak_process_rss_bytes"] <= 0:
                raise ValueError(f"Missing per-process memory measurement in {path}")
            if args.method == "LKH-3" and row["binary_sha256"] != binary_sha256:
                raise ValueError(f"Unexpected LKH-3 version in {path}")
            check_result(row, coordinates[index], seconds)
            scores[index] = row
        return scores

    if args.output.exists():
        if check_rows(args.output).keys() != coordinates.keys():
            raise ValueError("Finalized shard is incomplete")
        return
    archived = archived_native(args.archived, args, coordinates, fingerprints, seconds, binary_sha256)
    completed = check_rows(journal, partial=True)
    done = {**archived, **completed}
    missing = [item for item in coordinates.items() if item[0] not in done]
    if missing:
        worker = partial(run_case, args.method, args.group, seconds, cpu_name(), args.binary,
                         binary_sha256, args.profile, source_ids)
        errors = []
        with journal.open("a", encoding="utf-8") as stream, ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = [pool.submit(worker, item) for item in missing]
            for task in as_completed(pending):
                try:
                    index, result = task.result()
                except (RuntimeError, ValueError, OSError) as error:
                    errors.append(str(error))
                    continue
                done[index] = result
                stream.write(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
                stream.flush()
        if errors:
            raise RuntimeError(f"{len(errors)} cases still need a verified tour: {errors[:3]}")
    if done.keys() != coordinates.keys():
        raise ValueError("Incomplete timed results")
    pending = args.output.with_suffix(".pending")
    with gzip.GzipFile(pending, "wb", compresslevel=4, mtime=0) as stream:
        for index in sorted(done):
            stream.write((json.dumps(done[index], allow_nan=False, separators=(",", ":")) + "\n").encode())
    pending.replace(args.output)
    journal.unlink(missing_ok=True)
    late = sum(row["continued_to_first"] for row in done.values())
    print(f"{args.method} {args.group} {args.start}:{args.stop}: "
          f"{len(archived)} archived, {len(done) - late} within budget, {late} first feasible afterwards", flush=True)


if __name__ == "__main__":
    main()
