"""Time-limited OR-Tools references and one-tree lower bounds."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import ortools
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from instances import instance_hash, test_cases, valid_length


COST_SCALE = 1_000_000


def distances(xy):
    xy = xy.astype(np.float64, copy=False)
    return np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)


def one_tree_lower_bound(matrix):
    # Prim's algorithm on the customer graph permits zero-cost edges
    # between distinct customers at identical coordinates.
    customers = matrix[1:, 1:]
    visited = np.zeros(len(customers), dtype=bool)
    visited[0] = True
    nearest = customers[0].copy()
    nearest[0] = np.inf
    tree = 0.0
    for _ in range(1, len(customers)):
        node = np.argmin(nearest)
        tree += nearest[node]
        visited[node] = True
        np.minimum(nearest, customers[node], out=nearest)
        nearest[visited] = np.inf
    depot_edges = np.partition(matrix[0, 1:], 1)[:2]
    return float(tree + depot_edges.sum())


def solve(xy, milliseconds):
    matrix = distances(xy)
    lower_bound = one_tree_lower_bound(matrix)
    start = perf_counter()
    size = len(xy)
    count = (size - 1) // 2
    manager = pywrapcp.RoutingIndexManager(size, 1, 0)
    model = pywrapcp.RoutingModel(manager)
    callback = model.RegisterTransitMatrix(np.rint(matrix * COST_SCALE).astype(np.int64).tolist())
    model.SetArcCostEvaluatorOfAllVehicles(callback)
    model.AddConstantDimension(1, size, True, "VisitOrder")
    order = model.GetDimensionOrDie("VisitOrder")
    solver = model.solver()
    for pickup in range(1, count + 1):
        p = manager.NodeToIndex(pickup)
        d = manager.NodeToIndex(pickup + count)
        model.AddPickupAndDelivery(p, d)
        solver.Add(order.CumulVar(p) < order.CumulVar(d))
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(milliseconds)
    result = model.SolveWithParameters(params)
    seconds = perf_counter() - start
    if result is None:
        raise RuntimeError(f"OR-Tools returned no route (status {model.status()})")
    route = []
    index = model.Start(0)
    while not model.IsEnd(index):
        route.append(manager.IndexToNode(index))
        index = result.Value(model.NextVar(index))
    route.append(0)
    length = valid_length(xy, route)
    if length + 1e-9 < lower_bound:
        raise ValueError("Feasible tour shorter than its one-tree lower bound")
    return route, length, lower_bound, seconds, model.status()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lilim100", type=Path)
    parser.add_argument("--lilim200", type=Path)
    parser.add_argument("--synthetic-per-cell", type=int, default=0)
    parser.add_argument("--milliseconds", type=int, default=2500)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.milliseconds < 1 or not 0 <= args.synthetic_per_cell <= 10_000:
        parser.error("Use a positive time budget and a valid subset size")
    cases = list(test_cases(args.lilim100, args.lilim200, args.synthetic_per_cell))
    if not cases:
        parser.error("Select at least one test case")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        for i, case in enumerate(cases, 1):
            route, length, lower, elapsed, status = solve(case.xy, args.milliseconds)
            record = dict(case_id=case.case_id, group=case.group, method="OR-Tools",
                          instance_sha256=instance_hash(case.xy), customers=len(case.xy) - 1,
                          length=length, lower_bound=lower, wall_seconds=elapsed,
                          canonical_route=route, original_route=[case.node_ids[j] for j in route],
                          search_budget_ms=args.milliseconds, routing_status=status,
                          ortools_version=ortools.__version__, platform=platform.platform())
            file.write(json.dumps(record, allow_nan=False) + "\n")
            file.flush()
            if i % 10 == 0 or i == len(cases):
                print(f"OR-Tools: {i}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
