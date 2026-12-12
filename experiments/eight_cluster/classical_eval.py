"""Apply the two pinned classical solvers to a shard of the shared test set."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import partial
import gzip
import json
from pathlib import Path
from subprocess import TimeoutExpired
from time import perf_counter

from benchmark import CLASSICAL, PUBLIC, digest, load_test
from classical_main import LIMITS, cpu_name, one, records, verify
from classical_search import PROTOCOL, solve_case
from instances import instance_hash, valid_length


def solve(method, binary, binary_hash, cpu, group, item, *, search_ms=None, watchdog_seconds=None):
    started = perf_counter()
    if search_ms is not None:
        LIMITS[method] = search_ms
    try:
        index, record = one(method, binary, binary_hash, cpu, group, item)
    except (RuntimeError, ValueError, TimeoutExpired) as error:
        index, coordinates = item
        record = dict(group=group, case_id=f"{group}-{index:05d}", method=method,
                      instance_sha256=instance_hash(coordinates), canonical_route=None, length=None,
                      status=f"{type(error).__name__}: {error}", search_budget_ms=LIMITS[method],
                      worker_cpu=cpu, customers=len(coordinates) - 1)
    record["end_to_end_seconds"] = perf_counter() - started
    if watchdog_seconds is not None:
        record["watchdog_seconds"] = watchdog_seconds
    return index, record


def extend_lkh_watchdog(seconds):
    import lkh_reference

    class SolverProcess(lkh_reference.Popen):
        def communicate(self, input=None, timeout=None):
            return super().communicate(input=input, timeout=seconds if timeout == 30 else timeout)

    lkh_reference.Popen = SolverProcess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=CLASSICAL)
    parser.add_argument("group")
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--ortools-search-ms", type=int)
    parser.add_argument("--lkh-watchdog-seconds", type=int)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--convergence", action="store_true")
    args = parser.parse_args()
    if (args.binary is not None) != (args.method == "LKH-3"):
        parser.error("Provide the LKH-3 binary only for its solver")
    if args.convergence and (args.ortools_search_ms is not None or args.lkh_watchdog_seconds is not None):
        parser.error("Convergence runs use search progress to terminate")
    if args.ortools_search_ms is not None:
        if args.method != "OR-Tools" or args.ortools_search_ms <= 0:
            parser.error("A positive --ortools-search-ms applies only to OR-Tools")
        LIMITS[args.method] = args.ortools_search_ms
    if args.lkh_watchdog_seconds is not None:
        if args.method != "LKH-3" or args.lkh_watchdog_seconds <= 0:
            parser.error("A positive --lkh-watchdog-seconds applies only to LKH-3")
        extend_lkh_watchdog(args.lkh_watchdog_seconds)
    coordinates, manifest = load_test(args.data, args.group, args.start, args.stop)
    method = args.method
    search_ms = LIMITS[method]
    binary_hash = digest(args.binary) if args.binary else None
    if args.convergence:
        worker = partial(solve_case, method, args.binary, binary_hash, cpu_name(), args.group)
    else:
        worker = partial(solve, method, args.binary, binary_hash, cpu_name(), args.group,
                         search_ms=search_ms, watchdog_seconds=args.lkh_watchdog_seconds)
    executor = ThreadPoolExecutor if args.binary else ProcessPoolExecutor
    expected = set(range(args.start, args.stop))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    journal = args.output.with_suffix(".journal")
    results = {}
    bad_records = []
    source = journal if journal.exists() else args.output
    for record in records(source, allow_trailing=True):
        index = int(record["case_id"].rsplit("-", 1)[-1])
        if index not in expected or index in results:
            raise ValueError(f"Invalid case ID in existing shard: {record['case_id']}")
        if (record["instance_sha256"] != instance_hash(coordinates[index])
                or (args.retry_failed and record["canonical_route"] is None)):
            bad_records.append(record)
            continue
        if args.convergence and record.get("search_protocol") != PROTOCOL:
            raise ValueError(f"Incompatible search protocol: {record['case_id']}")
        if not args.convergence and record.get("search_budget_ms") != search_ms:
            raise ValueError(f"Incompatible search budget: {record['case_id']}")
        results[index] = record
    if source == args.output and args.output.exists() and not bad_records and results.keys() != expected:
        raise ValueError(f"Incomplete finalized shard: {args.output}")
    if bad_records:
        rejected = args.output.with_suffix(".rejected.jsonl")
        with rejected.open("a", encoding="utf-8") as stream:
            for record in bad_records:
                stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        remaining = journal.with_suffix(".journal.pending")
        with remaining.open("w", encoding="utf-8") as stream:
            for record in results.values():
                stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        remaining.replace(journal)
        print(f"Archived {len(bad_records)} rows for reevaluation", flush=True)
    pending = sorted(expected - results.keys())
    if pending:
        customers = len(next(iter(coordinates.values()))) - 1
        block_size = args.workers * 8 if args.convergence and method == "OR-Tools" and customers >= 300 else len(pending)
        print(f"Retained {len(results)} routes; {len(pending)} cases remain in blocks of {block_size}", flush=True)
        with journal.open("a", encoding="utf-8") as stream:
            for offset in range(0, len(pending), block_size):
                # Release native routing allocations between blocks on large instances.
                with executor(max_workers=args.workers) as workers:
                    jobs = [workers.submit(worker, (i, coordinates[i].copy())) for i in pending[offset:offset + block_size]]
                    for job in as_completed(jobs):
                        index, record = job.result()
                        if args.group in PUBLIC:
                            record["source_id"] = manifest["cases"][index]["source_id"]
                        results[index] = record
                        stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
                        stream.flush()
    failed = 0
    for index, record in results.items():
        if record["canonical_route"] is None:
            if record["instance_sha256"] != instance_hash(coordinates[index]):
                raise ValueError("Invalid coordinates for a failed solve")
            failed += 1
        elif args.convergence:
            length = valid_length(coordinates[index], record["canonical_route"])
            if abs(length - record["length"]) > 1e-8 or not 0.0 <= record["best_found_seconds"] <= record["end_to_end_seconds"]:
                raise ValueError(f"Invalid convergence result: {record['case_id']}")
        else:
            verify(record, args.group, index, coordinates[index], method)
    if pending or journal.exists() or not args.output.exists():
        temporary = args.output.with_suffix(".pending")
        with gzip.GzipFile(temporary, "wb", mtime=0, compresslevel=4) as stream:
            for index in sorted(results):
                stream.write((json.dumps(results[index], allow_nan=False, separators=(",", ":")) + "\n").encode())
        temporary.replace(args.output)
        journal.unlink(missing_ok=True)
    print(f"{method} {args.group} {args.start}:{args.stop} feasible={len(results) - failed} failed={failed}",
          flush=True)


if __name__ == "__main__":
    main()
