"""Verify complete publication tables from the frozen instance pools and solver outputs."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean, median

import numpy as np

from benchmark import ABLATION, CLASSICAL, CONSTRUCTORS, CONSTRUCTOR_BUDGETS, MAIN, PUBLIC, SEARCH_BUDGETS, TRANSFER
from benchmark import digest, load_test, save_json, specification
from collect import draw_curves, read_json, read_routes, training_results
from instances import instance_hash, valid_length
from matched_time import PROTOCOL, check_result


NEURAL = (*CONSTRUCTORS, "NCS", "N2S")
PROFILE = ("eight-080", "eight-120", "uniform-080", "uniform-120")


def route_paths(root, stage, group, method, variant="full"):
    label = method if method in CLASSICAL else f"{method}-{variant}-17"
    return sorted((root / stage / group / label).glob("*.jsonl.gz"))


def case_index(row, group, method, fingerprints, manifest):
    index = int(row["case_id"].rsplit("-", 1)[1])
    fields = (row["group"], row["method"], row["case_id"], row["instance_sha256"])
    expected = (group, method, f"{group}-{index:05d}", fingerprints.get(index))
    if fields != expected:
        raise ValueError(f"Wrong instance in {group} {method}: {row['case_id']}")
    if group in PUBLIC and row["source_id"] != manifest["cases"][index]["source_id"]:
        raise ValueError(f"Wrong Li & Lim source ID: {row['case_id']}")
    return index


def fit_info(root, group, method, native_epochs=200, *, variant="full"):
    native = method in ("NCS", "N2S")
    stage = f"train-{native_epochs}" if native and native_epochs != 200 else "train"
    folder = root / stage / group / f"{method}-{variant}-17"
    seal = read_json(folder / "done.json")
    config = seal["config"]
    expected = (method, group, variant, specification(group)[0], 17,
                2048 * native_epochs if native else 409600, native_epochs if native else 800, False, "random")
    fields = ("method", "group", "variant", "size", "seed", "examples", "epochs", "smoke", "initialization")
    if tuple(config[field] for field in fields) != expected:
        raise ValueError(f"Inconsistent training setup for {group} {method}")
    if config["data_sha256"] != read_json(root / "data" / group / "manifest.json")["sha256"]:
        raise ValueError(f"Wrong training data for {group} {method}")
    if digest(folder / seal["checkpoint"]) != seal["sha256"]:
        raise ValueError(f"Checkpoint checksum failure for {group} {method}")
    if native and native_epochs == 100:
        continuation = read_json(folder / "continuation.json")
        parent = read_json(root / "train-96" / group / f"{method}-full-17" / "done.json")
        if (seal["checkpoint"], continuation["parent_epochs"], continuation["target_epochs"],
                continuation["parent_sha256"], seal["validation_points"]) != (
                "epoch-99.pt", 96, 100, parent["sha256"], 101):
            raise ValueError(f"Unverified 100-epoch continuation for {group} {method}")
    return seal["sha256"]


def verify_neural(root, group, method, cases, fingerprints, manifest, checkpoints, *, profile=False,
                  native_epochs=200, validation=False, variant="full", evaluation_stage=None,
                  include_partial=False, native_budgets=SEARCH_BUDGETS):
    if group in MAIN:
        trained, stage = group, "evaluate"
    elif group.startswith("transfer-1-"):
        trained, stage = "uniform-120", "evaluate-uniform-pdp120"
    else:
        trained = "eight-120"
        stage = "evaluate" if group in PUBLIC else "evaluate-pdp120"
    if profile:
        stage = "profile"
    if native_epochs != 200 and method in ("NCS", "N2S"):
        stage = f"{'profile' if profile else 'evaluate'}-{native_epochs}"
        if native_budgets == (100, 200, 300):
            stage += "-budget300"
    if validation:
        stage = f"validate-{native_epochs}"
    if variant != "full":
        stage = "evaluate-ablation-s12800"
    if evaluation_stage is not None:
        stage = evaluation_stage
    widths = (1, 8) if profile else (8,)
    budgets = CONSTRUCTOR_BUDGETS if method in CONSTRUCTORS else native_budgets
    short_native = method in ("NCS", "N2S") and budgets == (500, 1000, 2000)
    early_native = method in ("NCS", "N2S") and budgets == (100, 200, 300)
    arrays = {(budget, width): np.full(len(cases), np.nan) for budget in budgets for width in widths}
    batches = defaultdict(dict)
    seen = defaultdict(set)
    hardware = set()
    paths = route_paths(root, stage, group, method, variant)
    if short_native and stage in ("evaluate-96", "profile-96"):
        paths += route_paths(root, stage + "-budget500", group, method, variant)
    for path in paths:
        for row in read_routes(path):
            if short_native and row["budget"] == 3000:
                # Keep the longer-budget raw records available for reproducibility.
                continue
            index = case_index(row, group, method, fingerprints, manifest)
            if (row["training_group"], row["checkpoint_sha256"], row["seed"], row["variant"]) != (
                    trained, checkpoints[trained, method], 17, variant):
                raise ValueError(f"Wrong frozen policy in {path}")
            if method in CONSTRUCTORS and row["chunk"] != 1280:
                raise ValueError(f"Incompatible sampling chunk in {path}")
            if group in MAIN and method == "CAADRL" and not (validation or profile):
                first = index // 8 * 8
                if (row["batch_size"], row["batch_first"], row["decode_seed"]) != (8, first, 4931807 + first):
                    raise ValueError(f"Wrong official sampling batch or seed in {path}")
            if (short_native or early_native) and row.get("decode_seed") != 4931807 + row["batch_first"]:
                raise ValueError(f"Wrong native evaluation seed in {path}")
            key = row["budget"], row["batch_limit"]
            if key not in arrays or not np.isnan(arrays[key][index]):
                raise ValueError(f"Duplicate or incompatible budget in {path}")
            length = valid_length(cases[index], row["canonical_route"])
            if not isclose(length, row["length"], rel_tol=1e-12, abs_tol=1e-8):
                raise ValueError(f"Tour length does not match in {path}")
            arrays[key][index] = length
            if profile:
                if (row["warmups"] != 3 or row["seconds"] <= 0 or row["allocated_bytes"] <= 0
                        or row["batch_size"] != row["batch_limit"]):
                    raise ValueError(f"Invalid profiling convention in {path}")
                info = (row["seconds"], row["allocated_bytes"], row["batch_size"])
                first = row["batch_first"]
                if batches[key].setdefault(first, info) != info:
                    raise ValueError(f"Inconsistent timing within a batch in {path}")
                seen[key, first].add(index)
                hardware.add(tuple(row["hardware"].get(field) for field in ("device", "torch", "cuda", "driver")))
    missing = {f"{budget}/{width}": int(np.isnan(array).sum()) for (budget, width), array in arrays.items()
               if np.isnan(array).any()}
    if missing and (profile or not include_partial):
        return {}, missing
    if not profile:
        return {budget: arrays[budget, 8] for budget in budgets}, missing
    if len(hardware) != 1:
        raise ValueError(f"Inconsistent GPU stack in {group} {method}")
    stack = hardware.pop()
    for key, values in batches.items():
        if any(len(seen[key, first]) != record[2] for first, record in values.items()):
            raise ValueError(f"Missing timed routes inside a profile batch in {group} {method}")
    profiles = {}
    for budget in budgets:
        single = list(batches[budget, 1].values())
        batch = list(batches[budget, 8].values())
        profiles[budget] = {
            "latency_ms": 1000 * median(row[0] for row in single),
            "throughput_cases_s": sum(row[2] for row in batch) / sum(row[0] for row in batch),
            "peak_allocated_mib": max(row[1] for row in single + batch) / 1024**2,
            "hardware": dict(zip(("gpu", "torch", "cuda", "driver"), stack)),
            "cases": len(cases),
        }
    return profiles, {}


def verify_classical(root, group, method, cases, fingerprints, manifest, seconds, *, profile=False):
    stage = "profile-classical" if profile else "classical-matched"
    values = {}
    for path in route_paths(root, stage, group, method):
        for row in read_routes(path):
            index = case_index(row, group, method, fingerprints, manifest)
            if row["protocol"] != PROTOCOL or index in values:
                raise ValueError(f"Unexpected classical route version in {path}")
            check_result(row, cases[index], seconds)
            if profile and row["peak_process_rss_bytes"] <= 0:
                raise ValueError(f"Missing CPU memory measurement in {path}")
            values[index] = row
    if values.keys() != cases.keys():
        return None, len(cases) - len(values)
    rows = [values[i] for i in cases]
    lengths = np.asarray([row["length"] for row in rows])
    within = np.asarray([not row["continued_to_first"] for row in rows])
    times = [row["end_to_end_seconds"] for row in rows]
    late = [row["first_feasible_seconds"] for row in rows if row["continued_to_first"]]
    result = {
        "mean_length": float(lengths.mean()),
        "cases": len(rows), "within_budget": int(within.sum()), "archived": sum(row["reused"] for row in rows),
        "wall_budget_s": seconds, "median_elapsed_ms": median(times) * 1000,
        "mean_elapsed_s": fmean(times), "latest_first_feasible_s": max(late) if late else None,
        "cpu": sorted({row["worker_cpu"] for row in rows}),
    }
    if profile:
        result["peak_process_rss_mib"] = max(row["peak_process_rss_bytes"] for row in rows) / 1024**2
    return (result, lengths, within), 0


def paired(values, reference):
    delta = values - reference
    shorter = int(np.sum(delta < -1e-8))
    longer = int(np.sum(delta > 1e-8))
    return dict(cases=len(delta), mean_difference=float(delta.mean()), shorter=shorter,
                ties=len(delta) - shorter - longer, longer=longer)


def method_ranking(panel, native_budget=max(SEARCH_BUDGETS)):
    methods = (*NEURAL, *CLASSICAL)
    by_group = {}
    for group, entries in panel.items():
        if any(method not in entries for method in methods) or any(
            (12800 if method in CONSTRUCTORS else native_budget) not in entries[method] for method in NEURAL
        ):
            continue
        lengths = {method: entries[method][12800 if method in CONSTRUCTORS else native_budget]["mean_length"]
                   for method in NEURAL}
        lengths.update((method, entries[method]["mean_length"]) for method in CLASSICAL)
        ranks = by_group[group] = {}
        for method, value in lengths.items():
            lower = sum(length < value for length in lengths.values())
            ties = sum(length == value for length in lengths.values())
            ranks[method] = 1 + lower + (ties - 1) / 2
    average = None
    if panel and by_group.keys() == panel.keys():
        average = {method: fmean(ranks[method] for ranks in by_group.values()) for method in methods}
    return {"by_group": by_group, "average": average}


def sample_ablation(root, group, cases, fingerprints, manifest, full, pending):
    results = {}
    if full is not None:
        results["full"] = {"mean_length": float(full.mean()), "cases": len(full)}
    for variant in ABLATION[1:]:
        label = f"ablation/{group}/{variant}"
        try:
            checksum = fit_info(root, group, "CAADRL", variant=variant)
        except FileNotFoundError:
            pending[label] = "Final checkpoint is unavailable"
            continue
        lengths, missing = verify_neural(root, group, "CAADRL", cases, fingerprints, manifest,
                                         {(group, "CAADRL"): checksum}, variant=variant)
        if missing:
            pending[label] = missing
            continue
        scores = lengths[12800]
        results[variant] = {"mean_length": float(scores.mean()), "cases": len(scores)}
        if full is not None:
            results[variant]["paired_vs_full"] = paired(scores, full)
    return results


def validation_comparison(root, native_epochs, output):
    methods = ("CAADRL", "NCS", "N2S")
    fits = {(group, method): fit_info(root, group, method, native_epochs) for group in MAIN for method in methods}
    results = {}
    pending = {}
    for group in MAIN:
        data = root / "data" / group
        manifest = read_json(data / "manifest.json")
        asset = data / "validation.npy"
        if digest(asset) != manifest["sha256"][asset.name]:
            raise ValueError(f"Validation pool checksum mismatch for {group}")
        cases = dict(enumerate(np.load(asset, allow_pickle=False)))
        fingerprints = {i: instance_hash(xy) for i, xy in cases.items()}
        table = results.setdefault(group, {})
        current = None
        for method in methods:
            scores, missing = verify_neural(root, group, method, cases, fingerprints, manifest, fits,
                                            native_epochs=native_epochs, validation=True)
            if missing:
                pending[f"{group}/{method}"] = missing
                continue
            table[method] = {budget: float(costs.mean()) for budget, costs in scores.items()}
            if method == "CAADRL":
                current = scores[12800]
            elif current is not None:
                table[method]["paired_vs_caadrl"] = paired(current, scores[3000])
        print(f"{group}: {len(table)} complete validation methods", flush=True)
    save_json(output / "validation-results.json", dict(native_epochs=native_epochs, results=results, pending=pending))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--native-epochs", type=int, choices=(96, 100, 200), default=200)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--sampling-ablation", action="store_true")
    parser.add_argument("--native-budgets", type=int, nargs=3, default=SEARCH_BUDGETS)
    parser.add_argument("--profile-all-main", action="store_true")
    args = parser.parse_args()
    native_steps = tuple(args.native_budgets)
    if native_steps != SEARCH_BUDGETS and (args.native_epochs != 96 or
                                          native_steps not in ((500, 1000, 2000), (100, 200, 300))):
        parser.error("Early and short evaluations require their fixed budgets and sealed 96-epoch weights")
    root = args.campaign
    profile_groups = MAIN if args.profile_all_main else PROFILE
    budgets = read_json(args.calibration)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.validation_only:
        validation_comparison(root, args.native_epochs, args.output)
        return
    results = {"main": {}, "transfer": {}, "public": {}, "profile": {}, "paired": {}, "pending": {}}
    if args.sampling_ablation:
        results["ablation"] = {}
    results["training"] = dict(native_epochs=args.native_epochs, native_examples=2048 * args.native_epochs,
                               constructive_updates=800, constructive_examples=409600,
                               native_search_budgets=list(native_steps))
    fits = {}
    for group in MAIN:
        for method in NEURAL:
            try:
                fits[group, method] = fit_info(root, group, method, args.native_epochs)
            except FileNotFoundError:
                if not args.allow_incomplete:
                    raise
                results["pending"][f"training/{group}/{method}"] = "Final checkpoint is unavailable"
    for group in (*MAIN, *TRANSFER, *PUBLIC):
        data = root / "data" / group
        count = read_json(data / "manifest.json")["examples"]["test"]
        cases, manifest = load_test(data, group, 0, count)
        fingerprints = {i: instance_hash(xy) for i, xy in cases.items()}
        panel = "main" if group in MAIN else "public" if group in PUBLIC else "transfer"
        table = results[panel].setdefault(group, {})
        comparisons = results["paired"].setdefault(group, {})
        current = None
        trained = group if group in MAIN else "uniform-120" if group.startswith("transfer-1-") else "eight-120"
        for method in NEURAL:
            if (trained, method) not in fits:
                results["pending"][f"{group}/{method}"] = "Final checkpoint is unavailable"
                continue
            scores, missing = verify_neural(root, group, method, cases, fingerprints, manifest, fits,
                                            native_epochs=args.native_epochs, native_budgets=native_steps)
            if missing:
                results["pending"][f"{group}/{method}"] = missing
                continue
            table[method] = {budget: {"mean_length": float(array.mean()), "cases": len(array)}
                             for budget, array in scores.items()}
            if method == "CAADRL":
                current = scores[12800]
            elif current is not None:
                comparisons[method] = paired(current, scores[max(scores)])
        if args.sampling_ablation and group in MAIN:
            results["ablation"][group] = sample_ablation(root, group, cases, fingerprints, manifest, current,
                                                        results["pending"])
        for method in CLASSICAL:
            result, missing = verify_classical(root, group, method, cases, fingerprints, manifest,
                                               budgets[group]["classical_wall_seconds"])
            if missing:
                results["pending"][f"{group}/{method}"] = missing
                continue
            table[method], lengths, within = result
            if current is not None:
                comparison = paired(current, lengths)
                comparison["within_budget_only"] = paired(current[within], lengths[within]) if within.any() else None
                comparisons[method] = comparison
        print(f"{panel} {group}: {len(table)} complete methods", flush=True)
        if group in profile_groups:
            subset = dict(list(cases.items())[:32])
            profiles = results["profile"].setdefault(group, {})
            for method in NEURAL:
                if (group, method) not in fits:
                    results["pending"][f"profile/{group}/{method}"] = "Final checkpoint is unavailable"
                    continue
                metrics, missing = verify_neural(root, group, method, subset, fingerprints, manifest,
                                                fits, profile=True, native_epochs=args.native_epochs,
                                                native_budgets=native_steps)
                if missing:
                    results["pending"][f"profile/{group}/{method}"] = missing
                else:
                    profiles[method] = metrics
            for method in CLASSICAL:
                result, missing = verify_classical(root, group, method, subset, fingerprints, manifest,
                                                   budgets[group]["classical_wall_seconds"], profile=True)
                if missing:
                    results["pending"][f"profile/{group}/{method}"] = missing
                else:
                    profiles[method] = result[0]
    hardware = {tuple(entry["hardware"].items())
                for table in results["profile"].values() for method in NEURAL if method in table
                for entry in table[method].values()}
    if len(hardware) > 1 or (not hardware and not args.allow_incomplete):
        raise ValueError(f"GPU profiling requires one common stack: {hardware}")
    results["ranks"] = {panel: method_ranking(results[panel], max(native_steps)) for panel in ("main", "public")}
    results["main_step_ranks"] = {}
    for panel, prefixes in (("main", ("eight-", "uniform-")), ("transfer", ("transfer-8-", "transfer-1-"))):
        for distribution, prefix in zip(("cluster", "uniform"), prefixes, strict=True):
            groups = {group: methods for group, methods in results[panel].items() if group.startswith(prefix)}
            results["ranks"][f"{panel}_{distribution}"] = method_ranking(groups, max(native_steps))
            if panel == "main":
                results["main_step_ranks"][distribution] = {step: method_ranking(groups, step) for step in native_steps}
    results["calibration_sha256"] = digest(args.calibration)
    if len(fits) == len(MAIN) * len(NEURAL):
        tasks = {"train": [(method, group, 17, "full") for group in MAIN for method in NEURAL]}
        native_stage = f"train-{args.native_epochs}" if args.native_epochs != 200 else "train"
        history, _ = training_results(root, tasks, curves_only=True, search_stage=native_stage)
        save_json(args.output / "validation-history.json", history)
        draw_curves(history, args.output)
    save_json(args.output / "verified-results.json", results)
    if results["pending"]:
        summary = f"{len(results['pending'])} unfinished cells in the publication audit"
        if not args.allow_incomplete:
            raise RuntimeError(summary)
        print(summary, flush=True)
        return
    print("All main results, transfer, Li & Lim and profiles verified", flush=True)


if __name__ == "__main__":
    main()
