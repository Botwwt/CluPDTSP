"""Recompute routes, audit coverage and produce tables and full training curves."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from benchmark import (CLASSICAL, CLUSTER_REFERENCE_DIRECTORY, CLUSTER_TRANSFER_RESULTS,
                       CLUSTER_TRANSFER_TRAINING, CONSTRUCTORS, CONSTRUCTOR_BUDGETS, MAIN, MAIN_SIZES,
                       PUBLIC, REFERENCE_DIRECTORY, SEARCH_BUDGETS, TEST_EXAMPLES, TRANSFER, TRANSFER_EXAMPLES,
                       clustered, digest, load_test, save_json)
from classical_search import PROTOCOL
from instances import instance_hash, valid_length
from package import NEURAL, slices, task_lists


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_routes(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def reference_path(root, group, method, start):
    if clustered(group):
        return root / CLUSTER_REFERENCE_DIRECTORY / group / f"{start}.jsonl.gz"
    return root / REFERENCE_DIRECTORY / group / method / f"{start}.jsonl.gz"


def reference_rows(path, group, method):
    rows = read_routes(path)
    if clustered(group):
        return [dict(group=row["group"], case_id=row["case_id"], instance_sha256=row["instance_sha256"],
                     **next(result for result in row["results"] if result["method"] == method)) for row in rows]
    return rows


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def training_results(root, tasks, *, curves_only=False, search_stage="train"):
    history = []
    finals = {}
    for method, group, seed, variant in tasks["train"]:
        if curves_only and (seed, variant) != (17, "full"):
            continue
        stage = search_stage if method in ("NCS", "N2S") else "train"
        run = root / stage / group / f"{method}-{variant}-{seed}"
        marker = read_json(run / "done.json")
        config = marker["config"]
        if (config["method"], config["group"], config["seed"], config["variant"]) != (method, group, seed, variant):
            raise ValueError(f"Wrong training lineage: {run}")
        if config["initialization"] != "random" or config["smoke"] or digest(run / marker["checkpoint"]) != marker["sha256"]:
            raise ValueError(f"Invalid final checkpoint: {run}")
        budget = config["epoch_size"] * config["validation_interval"]
        expected = set(range(0, config["examples"] + 1, budget)) | {config["examples"]}
        actual = set()
        for record in sorted((run / "validation").glob("*.json")):
            point = read_json(record)
            actual.add(point["examples"])
            if seed == 17 and variant == "full":
                history.append(dict(group=group, method=method, **point))
        if actual != expected or len(actual) != marker["validation_points"]:
            raise ValueError(f"Missing entries in the training curve: {run}")
        finals[group, method, seed, variant] = marker["sha256"]
    return history, finals


def audit_eight_cluster_references(root, tasks):
    summary = defaultdict(list)
    for method, group, start, stop in tasks["classical"]:
        if not group.startswith("eight-"):
            continue
        cases, _ = load_test(root / "data" / group, group, start, stop)
        rows = reference_rows(reference_path(root, group, method, start), group, method)
        if {row["case_id"] for row in rows} != {f"{group}-{i:05d}" for i in cases} or len(rows) != len(cases):
            raise ValueError(f"Incomplete classical shard: {method} {group} {start}")
        for row in rows:
            index = int(row["case_id"].rsplit("-", 1)[-1])
            xy = cases[index]
            if row["instance_sha256"] != instance_hash(xy):
                raise ValueError(f"Classical coordinate mismatch: {row['case_id']}")
            if row["canonical_route"] is None:
                value = None
            else:
                value = valid_length(xy, row["canonical_route"])
                if abs(value - row["length"]) > 1e-8:
                    raise ValueError(f"Classical length mismatch: {row['case_id']}")
            summary[group, method].append(value)
    return [dict(group=group, method=method, count=len(scores), feasible=sum(value is not None for value in scores),
                 mean_length=float(np.mean(scores)) if None not in scores else None)
            for (group, method), scores in sorted(summary.items())]


def scan_references(root, tasks):
    fingerprints = {}
    for (group,) in tasks["data"]:
        data = root / "data" / group
        size = read_json(data / "manifest.json")["examples"]["test"]
        cases, _ = load_test(data, group, 0, size)
        if any(np.ptp(xy, axis=0).max() <= 0 for xy in cases.values()):
            raise ValueError(f"Degenerate coordinate pool: {group}")
        fingerprints[group] = [instance_hash(cases[i]) for i in range(size)]
    review = []
    for task, (method, group, start, stop) in enumerate(tasks["classical"]):
        path = reference_path(root, group, method, start)
        if not path.exists():
            review.append(dict(task=task, group=group, method=method, start=start, status="missing", affected=stop-start))
            continue
        rows = reference_rows(path, group, method)
        expected = {f"{group}-{i:05d}": fingerprints[group][i] for i in range(start, stop)}
        affected = len(expected) - len(rows)
        affected += sum(expected.get(row["case_id"]) != row["instance_sha256"] for row in rows)
        if affected:
            review.append(dict(task=task, group=group, method=method, start=start, status="fingerprint mismatch",
                               affected=affected))
    return review


def collect_routes(root, tasks, finals, *, native_arrays=None, uniform_global=False):
    results = defaultdict(dict)
    failures = []
    diagnostics = defaultdict(list)
    profiles = defaultdict(dict)
    public_ids = {}
    groups = {row[0] for row in tasks["data"]}
    inputs = {}
    for group in groups:
        directory = root / "data" / group
        manifest = read_json(directory / "manifest.json")
        asset = "public.npz" if group in PUBLIC else "test.npy"
        if digest(directory / asset) != manifest["sha256"][asset]:
            raise ValueError(f"Test data checksum mismatch: {group}")
        cases, _ = load_test(directory, group, 0, manifest["examples"]["test"])
        hashes = {i: instance_hash(xy) for i, xy in cases.items()}
        truth = np.load(directory / "test-truth.npy", mmap_mode="r") if group.startswith("eight-") else None
        inputs[group] = cases, hashes, truth
        if group in PUBLIC:
            public_ids[group] = [case["source_id"] for case in manifest["cases"]]

    def audit(row, group, method, start, stop):
        key = row["case_id"]
        i = int(key.rsplit("-", 1)[-1])
        cases, hashes, _ = inputs[group]
        if (row["group"], row["method"], key) != (group, method, f"{group}-{i:05d}") or not start <= i < stop:
            raise ValueError(f"Unexpected solver result: {key}")
        if row["instance_sha256"] != hashes[i]:
            raise ValueError(f"Unpaired input: {key}")
        if group in PUBLIC and row["source_id"] != public_ids[group][i]:
            raise ValueError(f"Public case ID mismatch: {key}")
        if row["canonical_route"] is None and method in CLASSICAL:
            failures.append(dict(group=group, method=method, case_id=key, status=row["status"]))
            return i, float("nan")
        length = valid_length(cases[i], row["canonical_route"])
        if abs(length - row["length"]) > 1e-8:
            raise ValueError(f"Route length mismatch: {key}")
        return i, length

    reference_times = defaultdict(list)
    reference_incumbents = defaultdict(Counter)
    native_lengths = defaultdict(dict)
    equal_time_budgets = {}
    for method, group, start, stop in tasks["classical"]:
        rows = reference_rows(reference_path(root, group, method, start), group, method)
        if len(rows) != stop - start:
            raise ValueError(f"Incomplete classical shard: {method} {group} {start}")
        if clustered(group) and group not in equal_time_budgets:
            settings = read_json(root / "probes" / "equal-time-pdp120-20261208" / f"calibration-{group}.json")[group]
            allowance = settings["classical_wall_seconds"]
            if not np.isfinite(allowance) or allowance <= 0 or allowance != settings["caadrl_seconds_per_case"]:
                raise ValueError(f"Unequal wall-clock allowance: {group}")
            if group.startswith("transfer-8-"):
                manifest = read_json(root / "data" / group / "manifest.json")
                if (settings["test_sha256"] != manifest["sha256"]["test.npy"]
                        or settings["authorized_test_cases"] != TRANSFER_EXAMPLES
                        or settings["checkpoint_sha256"] != finals[CLUSTER_TRANSFER_TRAINING, "CAADRL", 17, "full"]):
                    raise ValueError(f"Budget calibrated on a different benchmark or checkpoint: {group}")
            equal_time_budgets[group] = allowance
        for row in rows:
            i, length = audit(row, group, method, start, stop)
            if clustered(group):
                if row["wall_budget_seconds"] != equal_time_budgets[group]:
                    raise ValueError(f"Reference allowance differs from CAADRL: {row['case_id']}")
                if np.isfinite(length) and not 0.0 <= row["best_found_seconds"] <= row["wall_budget_seconds"]:
                    raise ValueError(f"Classical route arrived beyond the deadline: {row['case_id']}")
            elif row.get("search_protocol") != PROTOCOL:
                raise ValueError(f"Unexpected classical search protocol: {group} {method}")
            if np.isfinite(length):
                best, total = row["best_found_seconds"], row["end_to_end_seconds"]
                if not 0.0 <= best <= total or not np.isfinite(total):
                    raise ValueError(f"Invalid classical search times: {row['case_id']}")
                reference_times[group, method].append((best, total))
                if clustered(group):
                    reference_incumbents[group, method][row["incumbent_source"]] += 1
                    if row["incumbent_source"] == "native_tour" or row.get("native_tours", 0) or row.get("search_work", 0):
                        reference_incumbents[group, method]["native_reported"] += 1
                    if row["incumbent_source"] == "native_tour":
                        native_lengths[group, method][i] = length
            cell = results[group, method, "full", 17, 0]
            if i in cell:
                raise ValueError(f"Duplicate classical route: {group} {i}")
            cell[i] = length

    for stage in ("evaluate", "profile"):
        for group, train_group, method, seed, variant, start, stop in tasks[stage]:
            main_fit = (seed, variant) == (17, "full")
            budgets = ((CONSTRUCTOR_BUDGETS if main_fit or uniform_global else (0,))
                       if method in CONSTRUCTORS else SEARCH_BUDGETS)
            directory = CLUSTER_TRANSFER_RESULTS if stage == "evaluate" and group.startswith("transfer-8-") else stage
            if uniform_global and not main_fit:
                directory = "evaluate-uniform-global"
            rows = read_routes(root / directory / group / f"{method}-{variant}-{seed}" / f"{start}.jsonl.gz")
            expected = {(case, budget, width) for case in range(start, stop) for budget in budgets
                        for width in ((1, 8) if stage == "profile" else (8,))}
            for row in rows:
                i, length = audit(row, group, method, start, stop)
                if row["training_group"] != train_group or row["checkpoint_sha256"] != finals[train_group, method, seed, variant]:
                    raise ValueError(f"Unexpected model for {row['case_id']}")
                budget = row["budget"]
                width = row["batch_limit"]
                expected.remove((i, budget, width))
                if stage == "profile":
                    info = profiles[group, method, budget, width]
                    info[row["batch_first"]] = (row["seconds"], row["allocated_bytes"], row["reserved_bytes"],
                                                 row["hardware"]["device"])
                    continue
                key = group, method, variant, seed, budget
                results[key][i] = length
                truth = inputs[group][2]
                if truth is not None and (seed, variant) == (17, "full"):
                    labels = truth[i, np.asarray(row["canonical_route"][1:-1]) - 1]
                    diagnostics[key].append(1 + np.count_nonzero(np.diff(labels)) - len(np.unique(labels)))
            if expected:
                raise ValueError(f"Missing budget or route: {group} {method} {start}")
    for group, method, variant, seed, budget in results:
        if set(results[group, method, variant, seed, budget]) != inputs[group][0].keys():
            raise ValueError(f"Incomplete cohort: {group} {method} {budget}")

    sizes = {group: len(cases) for group, (cases, _, _) in inputs.items()}
    means = []
    arrays = {}
    for key, scores in sorted(results.items()):
        group, method, variant, seed, budget = key
        values = np.fromiter((scores[i] for i in range(sizes[group])), float)
        arrays[key] = values
        finite = np.isfinite(values)
        record = dict(group=group, method=method, variant=variant, seed=seed, budget=budget,
                      count=len(values), feasible=int(finite.sum()),
                      length=float(values.mean()) if finite.all() else None,
                      mean_spatial_cluster_reentries=float(np.mean(diagnostics[key])) if key in diagnostics else None)
        if method in CLASSICAL:
            if group in equal_time_budgets:
                record["wall_budget_s"] = equal_time_budgets[group]
                record["initial_incumbents"] = reference_incumbents[group, method]["initial_tour"]
                record["native_incumbents"] = reference_incumbents[group, method]["native_tour"]
                record["native_returns"] = reference_incumbents[group, method]["native_reported"]
                record["native_return_missing"] = len(values) - record["native_returns"]
                native = native_lengths[group, method]
                record["native_feasible"] = len(native)
                record["native_length"] = float(np.mean(list(native.values()))) if len(native) == len(values) else None
                record["native_mean_on_available_cases"] = float(np.mean(list(native.values()))) if native else None
                if native_arrays is not None:
                    native_arrays[key] = np.fromiter((native.get(i, np.nan) for i in range(len(values))), float)
            if reference_times[group, method]:
                time_to_best, elapsed = np.asarray(reference_times[group, method]).T
                record.update(mean_time_to_best_s=float(time_to_best.mean()), mean_end_to_end_s=float(elapsed.mean()),
                              median_end_to_end_s=float(np.median(elapsed)), p95_end_to_end_s=float(np.quantile(elapsed, .95)))
        means.append(record)
    resources = []
    for (group, method, budget, batch), metrics in sorted(profiles.items()):
        seconds, allocated, reserved, gpu = zip(*metrics.values(), strict=True)
        if len(set(gpu)) != 1:
            raise ValueError("Profiling used multiple GPU models")
        resources.append(dict(group=group, method=method, budget=budget, batch_size=batch, gpu=gpu[0],
                              batches=len(seconds), median_batch_s=float(np.median(seconds)),
                              p95_batch_s=float(np.quantile(seconds, .95)), peak_allocated_bytes=max(allocated),
                              peak_reserved_bytes=max(reserved)))
    return means, arrays, failures, resources, public_ids


def paired_tables(arrays, public_ids):
    comparisons = []
    for (group, method, variant, seed, budget), values in sorted(arrays.items()):
        if (method, variant, seed) != ("CAADRL", "full", 17):
            continue
        for reference in (*NEURAL[1:], *CLASSICAL):
            native_budget = 0 if reference in CLASSICAL else max(
                CONSTRUCTOR_BUDGETS if reference in CONSTRUCTORS else SEARCH_BUDGETS)
            other = arrays[group, reference, "full", 17, native_budget]
            strata = {"all": np.ones(len(values), dtype=bool)}
            if group in public_ids:
                codes = ["lrc" if name.startswith("lrc") else name[:2] for name in public_ids[group]]
                strata.update({code: np.asarray(codes) == code for code in sorted(set(codes))})
            for label, subset in strata.items():
                selected = np.isfinite(values) & np.isfinite(other) & subset
                if not selected.any():
                    continue
                delta = values[selected] - other[selected]
                comparisons.append(dict(group=group, stratum=label, caadrl_budget=budget, reference=reference,
                                        reference_budget=native_budget, pairs=len(delta),
                                        mean_difference=float(delta.mean()),
                                        improvement_percent=float(-100 * delta.mean() / other[selected].mean()),
                                        wins=int((delta < -1e-8).sum()), ties=int((abs(delta) <= 1e-8).sum()),
                                        losses=int((delta > 1e-8).sum())))
    return comparisons


def ablation_table(arrays, seeds):
    records = []
    variants = sorted({key[2] for key in arrays if key[1] == "CAADRL"}, key=lambda key: (key != "full", key))
    for group in MAIN:
        if not group.startswith("eight-"):
            continue
        for variant in variants:
            lengths = [float(arrays[group, "CAADRL", variant, seed, 0].mean()) for seed in seeds]
            record = dict(group=group, variant=variant, cases_per_seed=len(arrays[group, "CAADRL", variant, 17, 0]),
                          mean=float(np.mean(lengths)), training_seeds=len(seeds))
            if len(seeds) > 1:
                record["sd"] = float(np.std(lengths, ddof=1))
            record.update({f"seed_{seed}": value for seed, value in zip(seeds, lengths, strict=True)})
            records.append(record)
    return records


def uniform_global_comparison(arrays, seeds):
    rows = []
    for group in MAIN:
        if not group.startswith("uniform-"):
            continue
        for budget in CONSTRUCTOR_BUDGETS:
            full = np.stack([arrays[group, "CAADRL", "full", seed, budget] for seed in seeds])
            removed = np.stack([arrays[group, "CAADRL", "no-global", seed, budget] for seed in seeds])
            by_seed = full.mean(axis=1), removed.mean(axis=1)
            paired_delta = (removed - full).mean(axis=1)
            has_replicates = len(seeds) > 1
            rows.append(dict(group=group, budget=budget, cases_per_seed=full.shape[1], seeds=len(seeds),
                             full_mean=float(by_seed[0].mean()),
                             full_sd=float(by_seed[0].std(ddof=1)) if has_replicates else None,
                             no_global_mean=float(by_seed[1].mean()),
                             no_global_sd=float(by_seed[1].std(ddof=1)) if has_replicates else None,
                             mean_no_global_minus_full=float(paired_delta.mean()),
                             sd_no_global_minus_full=float(paired_delta.std(ddof=1)) if has_replicates else None,
                             full_shorter_seeds=int((paired_delta > 1e-8).sum())))
    return rows


def write_uniform_global_table(path, records):
    has_replicates = records[0]["seeds"] > 1
    description = ("Means and sample standard deviations are computed across independent fits on the paired test cases. "
                   if has_replicates else "Values are mean lengths on the paired test cases for the main seed. ")
    lines = ["# Global attention on uniform PDP", "",
             description + "A positive difference favors the full policy.", "",
             "| Size | Budget | Full | Without Global | Difference |",
             "| --- | --- | ---: | ---: | ---: |"]
    for row in records:
        size = int(row["group"].rsplit("-", 1)[-1])
        budget = f"S{row['budget']:,}" if row["budget"] else "Greedy"
        full = f"{row['full_mean']:.3f}"
        removed = f"{row['no_global_mean']:.3f}"
        if has_replicates:
            full += f" ± {row['full_sd']:.3f}"
            removed += f" ± {row['no_global_sd']:.3f}"
        lines.append(f"| PDP{size} | {budget} | {full} | {removed} | {row['mean_no_global_minus_full']:+.3f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def highlights(values):
    eligible = sorted({value for value in values if value is not None})
    first = eligible[0] if eligible else None
    second = next((value for value in eligible if value - first > 1e-8), None)
    cells = []
    for value in values:
        if value is None:
            cells.append("Incomplete coverage")
        elif abs(value - first) <= 1e-8:
            cells.append(f"**{value:.3f}**")
        elif second is not None and abs(value - second) <= 1e-8:
            cells.append(f"<u>{value:.3f}</u>")
        else:
            cells.append(f"{value:.3f}")
    return cells


def write_main_tables(path, means, paired, *, transfer_only=False):
    mapping = {(r["group"], r["method"], r["budget"]): r.get("native_length", r["length"])
               for r in means if (r["variant"], r["seed"]) == ("full", 17)}
    native_counts = {(r["group"], r["method"]): (r["native_feasible"], r["count"])
                     for r in means if "native_feasible" in r}
    display = {"Heter": "Heter-AM", "POMO": "POMO-PDP"}
    layout = [(name, budget) for name in (*NEURAL, "LKH-3", "OR-Tools")
              for budget in (CONSTRUCTOR_BUDGETS if name in CONSTRUCTORS else
                             SEARCH_BUDGETS if name in ("NCS", "N2S") else (0,))]
    maximum = max(CONSTRUCTOR_BUDGETS)
    gap = {row["group"]: row for row in paired if row["stratum"] == "all"
           and row["caadrl_budget"] == maximum and row["reference"] == "LKH-3"}
    in_size = [group for group in MAIN if group.startswith("eight-")]
    transfer = [group for group in TRANSFER if group.startswith("transfer-8-")]
    uniform = [group for group in MAIN if group.startswith("uniform-")]
    content = ["# Main results", "",
               "Mean Euclidean tour length. Bold and underlining mark the shortest and second distinct means.", ""]

    def table(groups, headers, coverage):
        content.append("| " + " | ".join(("Method", "Budget", *headers)) + " |")
        content.append("| --- | --- |" + " ---: |" * len(groups))
        by_size = [highlights([mapping[group, name, budget] for name, budget in layout]) for group in groups]
        for row, (name, budget) in enumerate(layout):
            if name in CLASSICAL:
                mode = "Matched wall time" if clustered(groups[0]) else "Search to plateau"
            elif name in CONSTRUCTORS:
                mode = f"S{budget:,}" if budget else "Greedy"
            else:
                mode = f"{budget:,} steps"
            values = []
            for group, cells in zip(groups, by_size, strict=True):
                value = cells[row]
                if value == "Incomplete coverage" and (group, name) in native_counts:
                    available, total = native_counts[group, name]
                    value = f"Unavailable ({available:,}/{total:,})"
                values.append(value)
            content.append("| " + " | ".join([display.get(name, name), mode, *values]) + " |")
        cells = [f"{-gap[group]['improvement_percent']:+.2f}"
                 if group in gap and gap[group]["pairs"] == count else "Incomplete coverage"
                 for group, count in zip(groups, coverage, strict=True)]
        content.append("| " + " | ".join(("CAADRL gap to LKH-3 (%)", f"S{maximum:,}", *cells)) + " |")
        content.append("")

    if transfer_only:
        content.extend(("## Table 1B. Eight-cluster PDP120 transfer", "",
                        f"Each neural method uses its own PDP120 fit on {TRANSFER_EXAMPLES:,} cases per size. "
                        "Classical solvers use the CAADRL S12,800 wall-clock allowance.", ""))
        table(transfer, [f"PDP{int(group.rsplit('-', 1)[-1])}" for group in transfer],
              [TRANSFER_EXAMPLES] * len(transfer))
    else:
        content.extend(("## Table 1. Eight spatial clusters", "",
                        f"Panel A uses size-matched fits and {TEST_EXAMPLES:,} test cases per size. "
                        f"Panel B transfers the PDP120 fits to {TRANSFER_EXAMPLES:,} test cases per size. "
                        "Classical solvers use the CAADRL S12,800 wall-clock allowance.", ""))
        headers = [f"{panel} · PDP{int(group.rsplit('-', 1)[-1])}"
                   for panel, groups in (("A", in_size), ("B", transfer)) for group in groups]
        table(in_size + transfer, headers,
              [TEST_EXAMPLES] * len(in_size) + [TRANSFER_EXAMPLES] * len(transfer))
        content.extend(("## Table 2. Uniform", "", f"The test set contains {TEST_EXAMPLES:,} cases per size.", ""))
        table(uniform, [f"PDP{int(group.rsplit('-', 1)[-1])}" for group in uniform], [TEST_EXAMPLES] * len(uniform))
    content.append("The signed gap is relative to the mean LKH-3 length on the paired cases. Negative values favor CAADRL. "
                   "Classical route lengths and their measured search times are paired in `classical-results.csv`.")
    content.append("Eight-cluster classical means use archived solver-native tours. An incomplete cell shows the "
                   "number of cases with an archived native tour within the deadline. Common starting tours are tracked separately.")
    path.write_text("\n".join(content) + "\n", encoding="utf-8")


def midranks(scores):
    return {method: 1 + sum(other < value - 1e-8 for other in scores.values())
            + 0.5 * (sum(abs(other - value) <= 1e-8 for other in scores.values()) - 1)
            for method, value in scores.items()}


def transfer_ranks(means):
    groups = [group for group in TRANSFER if group.startswith("transfer-8-")]
    methods = (*NEURAL, "LKH-3", "OR-Tools")
    budgets = {method: (max(CONSTRUCTOR_BUDGETS) if method in CONSTRUCTORS else
                        max(SEARCH_BUDGETS) if method in NEURAL else 0) for method in methods}
    lookup = {(row["group"], row["method"], row["budget"]): row for row in means}
    lengths = {}
    coverage = {}
    returns = {}
    ranks = {}
    for group in groups:
        rows = {method: lookup[group, method, budgets[method]] for method in methods}
        if any(row["count"] != TRANSFER_EXAMPLES for row in rows.values()):
            raise ValueError(f"The seven-way ranking requires evaluation on all {TRANSFER_EXAMPLES} cases for {group}")
        coverage[group] = {method: row.get("native_feasible", row["feasible"]) for method, row in rows.items()}
        returns[group] = {method: row.get("native_returns", row["feasible"]) for method, row in rows.items()}
        lengths[group] = {method: row.get("native_length", row["length"]) for method, row in rows.items()}
        complete = {method: lengths[group][method] for method, count in coverage[group].items()
                    if count == TRANSFER_EXAMPLES}
        if any(method not in complete for method in NEURAL) or any(
            length is None or not np.isfinite(length) for length in complete.values()
        ):
            raise ValueError(f"Incomplete route lengths for a ranked neural or fully covered method: {group}")
        ranks[group] = midranks(complete)
        incomplete = {method: -count for method, count in coverage[group].items() if method not in complete}
        ranks[group].update({method: rank + len(complete) for method, rank in midranks(incomplete).items()})
    averages = {method: mean(ranks[group][method] for group in groups) for method in methods}
    overall = {method: 1 + sum(other < value - 1e-8 for other in averages.values())
               for method, value in averages.items()}
    return dict(rank_protocol="verified_native_coverage_then_mean_length", cases_per_size=TRANSFER_EXAMPLES,
                ranked_budgets=budgets, means_by_group=lengths,
                verified_coverage_by_group=coverage, solver_returns_by_group=returns,
                ranks_by_group=ranks, average_ranks=averages, overall_ranks=overall,
                caadrl_top_two=overall["CAADRL"] <= 2, caadrl_average_at_most_two=averages["CAADRL"] <= 2)


def append_transfer_ranks(path, ranking):
    ranks = ranking["ranks_by_group"]
    averages = ranking["average_ranks"]
    overall = ranking["overall_ranks"]
    display = {"Heter": "Heter-AM", "POMO": "POMO-PDP"}
    columns = [f"PDP{int(group.rsplit('-', 1)[-1])}" for group in ranks]
    with path.open("a", encoding="utf-8") as stream:
        print("\n## Seven-method average ranks\n", file=stream)
        print("Ranks use S12,800 for construction, 3,000 steps for neural search, and matched wall time "
              "for classical solvers. The mean weights all four sizes equally. Per-size ties receive midranks. "
              "Equal means share the same overall position.\n", file=stream)
        print("Each size ranks fully covered methods by mean length. Methods with incomplete coverage follow "
              "in descending order of verified coverage. The report records solver returns and verified coverage separately.\n",
              file=stream)
        print("| Method | " + " | ".join(columns) + " | Mean rank | Overall rank |", file=stream)
        print("| --- |" + " ---: |" * (len(columns) + 2), file=stream)
        for method in sorted(averages, key=averages.get):
            row = [display.get(method, method), *(f"{values[method]:g}" for values in ranks.values()),
                   f"{averages[method]:.2f}", f"{overall[method]:g}"]
            print("| " + " | ".join(row) + " |", file=stream)


def draw_curves(history, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
    colors = dict(zip(NEURAL, ("#202b45", "#cb651e", "#168574", "#8a537d", "#567cbc"), strict=True))
    styles = dict(zip(NEURAL, ("-", "--", "-.", ":", (0, (4, 1.5, 1, 1.5))), strict=True))
    display = {"CAADRL": "CAADRL", "Heter": "Heter-AM", "POMO": "POMO-PDP", "NCS": "NCS", "N2S": "N2S"}
    figure, axes = plt.subplots(2, 4, figsize=(8.4, 4.1), sharex=True)
    figure.subplots_adjust(left=.09, right=.99, top=.95, bottom=.21, wspace=.34, hspace=.32)
    for row, layout in enumerate(("eight", "uniform")):
        for index, size in enumerate(MAIN_SIZES):
            axis = axes[row, index]
            group = f"{layout}-{size:03d}"
            for method in NEURAL:
                points = [point for point in history if point["group"] == group and point["method"] == method]
                axis.plot([point["examples"] / 1000 for point in points],
                          [point["mean_validation_length"] for point in points], color=colors[method],
                          label=display[method], lw=1.85 if method == "CAADRL" else 1.15, ls=styles[method])
            axis.set_title(f"{'Cluster' if row == 0 else 'Uniform'} · PDP{size}", loc="left", size=8.5)
            axis.yaxis.set_major_locator(MaxNLocator(4))
            axis.grid(axis="y", lw=.45, alpha=.25)
            axis.set_xticks([0, 200, 400])
            axis.set_xlim(0, 409.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(.52, .005), ncol=5, frameon=False)
    figure.supxlabel("Training instances (thousands)", x=.54, y=.105, size=9)
    figure.supylabel("Mean validation tour length", x=.012, size=9)
    figure.savefig(output / "convergence.pdf")
    figure.savefig(output / "convergence.png", dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--curves-only", action="store_true")
    mode.add_argument("--reference-audit", action="store_true")
    mode.add_argument("--reference-scan", action="store_true")
    mode.add_argument("--pdp120-transfer-only", action="store_true")
    mode.add_argument("--ablation-only", action="store_true")
    mode.add_argument("--uniform-global-only", action="store_true")
    parser.add_argument("--ablation-seeds", choices=(1, 3), default=3, type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = task_lists()
    seeds = (17,) if args.ablation_seeds == 1 else (17, 29, 43)
    tasks["train"] = [task for task in tasks["train"] if task[2] in seeds]
    tasks["evaluate"] = [task for task in tasks["evaluate"] if task[3] in seeds]
    if args.pdp120_transfer_only:
        groups = {group for group in TRANSFER if group.startswith("transfer-8-")}
        tasks["data"] = [task for task in tasks["data"] if task[0] in groups]
        tasks["classical"] = [task for task in tasks["classical"] if task[1] in groups]
        tasks["evaluate"] = [task for task in tasks["evaluate"] if task[0] in groups]
        tasks["train"] = [task for task in tasks["train"] if task[1:] == (CLUSTER_TRANSFER_TRAINING, 17, "full")]
        tasks["profile"] = []
    if args.ablation_only:
        groups = {group for group in MAIN if group.startswith("eight-")}
        tasks["data"] = [task for task in tasks["data"] if task[0] in groups]
        tasks["train"] = [task for task in tasks["train"] if task[0] == "CAADRL" and task[1] in groups]
        tasks["evaluate"] = [task for task in tasks["evaluate"] if task[0] in groups and task[2] == "CAADRL"]
        tasks["classical"] = []
        tasks["profile"] = []
    if args.uniform_global_only:
        groups = {group for group in MAIN if group.startswith("uniform-")}
        extra = [row for row in tasks["uniform-global"] if row[2] in seeds]
        tasks["data"] = [task for task in tasks["data"] if task[0] in groups]
        tasks["train"] = [task for task in tasks["train"] if task[0] == "CAADRL" and task[1] in groups]
        tasks["train"].extend(row[:4] for row in extra)
        tasks["evaluate"] = [task for task in tasks["evaluate"] if task[0] in groups and task[2] == "CAADRL"]
        tasks["evaluate"].extend((group, group, method, seed, variant, start, stop)
                                 for method, group, seed, variant, count, stride in extra
                                 for start, stop in slices(count, stride))
        tasks["classical"] = []
        tasks["profile"] = []
    if args.reference_audit:
        summary = audit_eight_cluster_references(args.root, tasks)
        write_csv(args.output / "eight-cluster-classical.csv", summary)
        print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
        return
    if args.reference_scan:
        flagged = scan_references(args.root, tasks)
        save_json(args.output / "classical-shards.json", flagged)
        print(json.dumps(flagged, indent=2), flush=True)
        return
    history, finals = training_results(args.root, tasks, curves_only=args.curves_only)
    if args.uniform_global_only:
        _, arrays, _, _, _ = collect_routes(args.root, tasks, finals, uniform_global=True)
        comparisons = uniform_global_comparison(arrays, seeds)
        write_csv(args.output / "uniform-global.csv", comparisons)
        write_uniform_global_table(args.output / "uniform-global.md", comparisons)
        save_json(args.output / "audit.json", dict(training_runs=len(finals), ablation_seeds=seeds,
                                                 comparisons=comparisons))
        return
    if args.ablation_only:
        _, arrays, _, _, _ = collect_routes(args.root, tasks, finals)
        results = ablation_table(arrays, seeds)
        write_csv(args.output / "ablation.csv", results)
        save_json(args.output / "audit.json", dict(training_runs=len(finals), comparisons=results, ablation_seeds=seeds))
        return
    if args.pdp120_transfer_only:
        native_arrays = {}
        means, arrays, failures, _, public_ids = collect_routes(args.root, tasks, finals, native_arrays=native_arrays)
        ranking = transfer_ranks(means)
        paired = paired_tables(arrays | native_arrays, public_ids)
        table = args.output / "main-tables.md"
        write_main_tables(table, means, paired, transfer_only=True)
        append_transfer_ranks(table, ranking)
        write_csv(args.output / "classical-results.csv", [row for row in means if row["method"] in CLASSICAL])
        save_json(args.output / "transfer-ranks.json", ranking)
        save_json(args.output / "audit.json", dict(training_runs=len(finals), evaluated_cells=len(arrays),
                                                 classical_failures=len(failures), cases_per_size=TRANSFER_EXAMPLES))
        return
    write_csv(args.output / "validation-history.csv", history)
    draw_curves(history, args.output)
    if args.curves_only:
        return
    native_arrays = {}
    means, arrays, failures, profiles, public_ids = collect_routes(args.root, tasks, finals, native_arrays=native_arrays)
    paired = paired_tables(arrays | native_arrays, public_ids)
    write_csv(args.output / "mean-lengths.csv", means)
    write_csv(args.output / "classical-results.csv", [row for row in means if row["method"] in CLASSICAL])
    write_csv(args.output / "paired-comparisons.csv", paired)
    write_main_tables(args.output / "main-tables.md", means, paired)
    label = "single-seed" if len(seeds) == 1 else "three-seed"
    write_csv(args.output / f"{label}-ablation.csv", ablation_table(arrays, seeds))
    write_csv(args.output / "runtime-memory.csv", profiles)
    if failures:
        write_csv(args.output / "classical-failures.csv", failures)
    save_json(args.output / "audit.json", dict(training_runs=len(finals), evaluated_cells=len(arrays),
                                             classical_failures=len(failures), convergence_points=len(history),
                                             ablation_seeds=seeds))


if __name__ == "__main__":
    main()
