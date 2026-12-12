"""Compare classical incumbents at a measured end-to-end wall-clock deadline."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import gzip
import json
import os
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ
from subprocess import DEVNULL, PIPE, STDOUT, Popen, TimeoutExpired
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmark import digest, load_test
from classical_main import cpu_name, records
from classical_search import LKH_UPDATE, feasible_initial_tour, solve_ortools
from instances import instance_hash, valid_length


def lkh_until(binary, xy, started, deadline):
    from lkh_reference import encode, read_tour

    problem, matrix = encode("pdtsp", xy)
    initial = feasible_initial_tour(matrix)
    initial_length = valid_length(xy, initial)
    observed = perf_counter()
    if observed >= deadline:
        raise RuntimeError("Deadline reached before a feasible initial tour was ready")
    best = dict(canonical_route=initial, length=initial_length, best_found_seconds=observed - started,
                incumbent_source="initial_tour", native_tours=0)
    parameters = ("PROBLEM_FILE = case.pdtsp\nOUTPUT_TOUR_FILE = case.tour\nINITIAL_TOUR_FILE = initial.tour\n"
                  "SUBGRADIENT = NO\nRUNS = 1\nSEED = 17\nPRECISION = 1\nMAX_TRIALS = 100000\nTRACE_LEVEL = 1\n")
    with TemporaryDirectory(prefix="pdtsp-time-lkh-") as temporary:
        folder = Path(temporary)
        (folder / "case.pdtsp").write_text(problem, encoding="ascii", newline="\n")
        tour = "\n".join(str(i + 1) for i in initial[:-1])
        (folder / "initial.tour").write_text(f"NAME: Initial\nTYPE: TOUR\nDIMENSION: {len(xy)}\n"
                                            f"TOUR_SECTION\n{tour}\n-1\nEOF\n", encoding="ascii", newline="\n")
        (folder / "case.par").write_text(parameters, encoding="ascii", newline="\n")
        if perf_counter() >= deadline:
            return dict(**best, solver_wall_seconds=perf_counter() - started, stop_reason="wall_deadline")

        output = folder / "case.tour"
        remainder = b""
        expected_cost = None
        with Popen([str(binary), "case.par"], cwd=folder, stdin=DEVNULL, stdout=PIPE, stderr=STDOUT, bufsize=0) as process:
            with DefaultSelector() as ready:
                ready.register(process.stdout, EVENT_READ)
                while (remaining := deadline - perf_counter()) > 0 and ready.select(remaining):
                    data = os.read(process.stdout.fileno(), 65536)
                    if not data:
                        break
                    *lines, remainder = (remainder + data).split(b"\n")
                    for raw in lines:
                        line = raw.decode("ascii", errors="replace")
                        match = LKH_UPDATE.match(line)
                        if match:
                            expected_cost = int(match[3]) if int(match[2] or 0) == 0 else None
                        if not line.startswith("Writing OUTPUT_TOUR_FILE:") or "done" not in line:
                            continue
                        if perf_counter() >= deadline:
                            break
                        try:
                            route = read_tour(output)
                            length = valid_length(xy, route)
                            cost = int(matrix[np.asarray(route[:-1]), np.asarray(route[1:])].sum())
                        except (OSError, ValueError, IndexError):
                            continue
                        observed = perf_counter()
                        if observed < deadline and (expected_cost is None or cost == expected_cost):
                            best["native_tours"] += 1
                            if length < best["length"]:
                                best.update(canonical_route=route, length=length, best_found_seconds=observed - started,
                                            incumbent_source="native_tour")
            if process.poll() is None and (remaining := deadline - perf_counter()) > 0:
                try:
                    process.wait(timeout=remaining)
                except TimeoutExpired:
                    pass
            stopped = perf_counter()
            reached_deadline = process.poll() is None
            if reached_deadline:
                process.kill()
            process.wait()
            if not reached_deadline and process.returncode != 0:
                raise RuntimeError(f"LKH-3 exited with code {process.returncode}")
        return dict(**best, solver_wall_seconds=stopped - started,
                    stop_reason="wall_deadline" if reached_deadline else "solver_finished")


def pair_case(binary, binary_hash, cpu, group, seconds, ortools_feasible_start, item):
    index, input_xy = item
    xy = input_xy.astype(np.float64, copy=False)
    fingerprint = instance_hash(xy)
    case_id = f"{group}-{index:05d}"
    methods = ("LKH-3", "OR-Tools") if index % 2 == 0 else ("OR-Tools", "LKH-3")
    paired = []
    for method in methods:
        started = perf_counter()
        deadline = started + seconds
        try:
            if method == "LKH-3":
                result = lkh_until(binary, xy, started, deadline)
            else:
                result = solve_ortools(xy, started, deadline=deadline, use_feasible_start=ortools_feasible_start)
        except (RuntimeError, ValueError) as error:
            result = dict(length=None, canonical_route=None, status=f"{type(error).__name__}: {error}")
        elapsed = perf_counter() - started
        if result["canonical_route"] is not None:
            if not 0 <= result["best_found_seconds"] <= seconds or abs(valid_length(xy, result["canonical_route"]) - result["length"]) > 1e-8:
                raise ValueError(f"Invalid timed incumbent: {method} {case_id}")
        info = dict(method=method, worker_cpu=cpu, end_to_end_seconds=elapsed, wall_budget_seconds=seconds)
        if method == "LKH-3":
            info["binary_sha256"] = binary_hash
        paired.append(dict(**info, **result))
    return index, dict(group=group, case_id=case_id, instance_sha256=fingerprint, results=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group")
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text("utf-8"))[args.group]
    xy, manifest = load_test(args.data, args.group, args.start, args.stop)
    if (calibration["test_sha256"] != manifest["sha256"]["test.npy"]
            or args.stop > calibration.get("authorized_test_cases", calibration["cases"])):
        raise ValueError("The timed test shard does not match its GPU calibration")
    seconds = calibration["classical_wall_seconds"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    journal = args.output.with_suffix(".journal")
    done = {}
    for row in records(journal, allow_trailing=True):
        index = int(row["case_id"].rsplit("-", 1)[1])
        if index in done or index not in xy or instance_hash(xy[index]) != row["instance_sha256"]:
            raise ValueError("Unexpected route in the timed evaluation journal")
        if any(result["wall_budget_seconds"] != seconds for result in row["results"]):
            raise ValueError("Unexpected budget in the timed evaluation journal")
        done[index] = row
    import lkh_reference
    import reference
    worker = partial(pair_case, args.binary, digest(args.binary), cpu_name(), args.group, seconds,
                     calibration.get("ortools_feasible_start", False))
    with journal.open("a", encoding="utf-8") as stream, ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(worker, item) for item in xy.items() if item[0] not in done]
        for job in as_completed(jobs):
            index, result = job.result()
            done[index] = result
            stream.write(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
    if done.keys() != xy.keys():
        raise ValueError("Incomplete timed evaluation shard")
    pending = args.output.with_suffix(".pending")
    with gzip.GzipFile(pending, "wb", compresslevel=4, mtime=0) as stream:
        for index in sorted(done):
            stream.write((json.dumps(done[index], allow_nan=False, separators=(",", ":")) + "\n").encode())
    pending.replace(args.output)
    journal.unlink(missing_ok=True)
    print(f"{args.group} {args.start}:{args.stop} verified at {seconds:.6f} s per solver", flush=True)


if __name__ == "__main__":
    main()
