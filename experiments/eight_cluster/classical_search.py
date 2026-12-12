"""Return the best feasible classical route and its observed search times."""

from importlib import import_module
from math import ceil, floor
from pathlib import Path
import re
from subprocess import DEVNULL, PIPE, STDOUT, Popen
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from instances import instance_hash, valid_length


PROTOCOL = "convergence-v1"
LKH_MIN_BLOCKS = 2
LKH_MAX_BLOCKS = 4
OR_STALL_SOLUTIONS = 64
OR_MAX_SOLUTIONS = 512

LKH_UPDATE = re.compile(r"^\*\s*(\d+):\s+Cost\s*=\s*(?:(\d+)_)?(\d+)")
LKH_TRIALS_DONE = re.compile(r"\bTrials\.min\s*=\s*(\d+)")


def meaningful_gain(previous, best):
    return previous - best >= max(1, ceil(0.001 * previous))


def feasible_initial_tour(matrix):
    pairs = (len(matrix) - 1) // 2
    available = set(range(1, len(matrix)))
    route = [0]
    while available:
        current = route[-1]
        eligible = (j for j in available if j <= pairs or j - pairs not in available)
        chosen = min(eligible, key=lambda j: (matrix[current, j], j))
        available.remove(chosen)
        route.append(chosen)
    return route + [0]


def lkh_block(binary, folder, seed, start, work, matrix, xy, trial_budget):
    from lkh_reference import checked_objective, read_tour

    parameters = ("PROBLEM_FILE = case.pdtsp\nOUTPUT_TOUR_FILE = case.tour\nINITIAL_TOUR_FILE = initial.tour\n"
                  f"SUBGRADIENT = NO\nRUNS = 1\nSEED = {seed}\nPRECISION = 1\n"
                  f"MAX_TRIALS = {trial_budget}\nTRACE_LEVEL = 1\n")
    (folder / "case.par").write_text(parameters, encoding="ascii", newline="\n")
    output = folder / "case.tour"
    output.unlink(missing_ok=True)
    events = []
    log = []
    last_write = None
    with Popen([str(binary), "case.par"], cwd=folder, stdin=DEVNULL, stdout=PIPE, stderr=STDOUT,
               encoding="utf-8", errors="replace", bufsize=1) as process:
        for line in process.stdout:
            log.append(line)
            update = LKH_UPDATE.match(line)
            if update is not None and int(update[2] or 0) == 0:
                events.append([work + int(update[1]), int(update[3]), perf_counter() - start])
            if line.startswith("Writing OUTPUT_TOUR_FILE:") and "done" in line:
                last_write = perf_counter() - start
        return_code = process.wait()
    report = "".join(log)
    if return_code != 0 or not output.is_file():
        raise RuntimeError(f"LKH-3 exited with code {return_code}: {report[-800:]}")
    route = read_tour(output)
    length = valid_length(xy, route)
    cost = int(matrix[np.asarray(route[:-1]), np.asarray(route[1:])].sum())
    if checked_objective(report, folder.name) != cost:
        raise ValueError("LKH-3 tour disagrees with its reported objective")
    count = LKH_TRIALS_DONE.search(report)
    trials = int(count[1]) if count is not None else 0
    stamp = next((elapsed for _, value, elapsed in events if value == cost), None)
    source = "trial_report"
    if stamp is None:
        stamp = last_write if last_write is not None else perf_counter() - start
        source = "tour_output" if last_write is not None else "solver_return"
        events.append([work + trials, cost, stamp])
    return route, length, cost, stamp, source, trials, events


def solve_lkh(binary, xy, started):
    from lkh_reference import encode

    contents, matrix = encode("pdtsp", xy)
    route = feasible_initial_tour(matrix)
    valid_length(xy, route)
    customers = len(xy) - 1
    if customers <= 120:
        trial_budget = 32
    elif customers <= 300:
        trial_budget = 16
    else:
        trial_budget = 4
    work = 0
    best = None
    trace = []
    reason = "trial_block_limit"
    with TemporaryDirectory(prefix="pdtsp-lkh-") as temporary:
        folder = Path(temporary)
        (folder / "case.pdtsp").write_text(contents, encoding="ascii", newline="\n")
        for block in range(LKH_MAX_BLOCKS):
            tour = "\n".join(str(i + 1) for i in route[:-1])
            (folder / "initial.tour").write_text(f"NAME: Initial\nTYPE: TOUR\nDIMENSION: {len(xy)}\n"
                                                f"TOUR_SECTION\n{tour}\n-1\nEOF\n", encoding="ascii", newline="\n")
            candidate = lkh_block(binary, folder, 17 + block, started, work, matrix, xy, trial_budget)
            trials, events = candidate[-2:]
            work += trials
            for event in events:
                if not trace or event[1] <= trace[-1][1]:
                    trace.append(event)
            previous_cost = best[2] if best is not None else None
            if best is None or (candidate[2], candidate[1]) < (best[2], best[1]):
                best = candidate
                route = candidate[0]
            if block + 1 >= LKH_MIN_BLOCKS and not meaningful_gain(previous_cost, best[2]):
                reason = "plateau"
                break
    route, length, _, best_seconds, source, _, _ = best
    return dict(canonical_route=route, length=length, best_found_seconds=best_seconds, best_time_source=source,
                search_work=work, work_unit="native trials", search_blocks=block + 1, trials_per_block=trial_budget,
                stop_reason=reason, incumbent_trace=trace)


def solve_ortools(xy, started, *, deadline=None, use_feasible_start=False):
    from ortools import __version__
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    from reference import COST_SCALE, distances, one_tree_lower_bound

    if __version__ != "9.14.6206":
        raise RuntimeError(f"Unexpected OR-Tools version {__version__}")
    matrix = distances(xy)
    costs = np.rint(matrix * COST_SCALE).astype(np.int64)
    initial_route = feasible_initial_tour(costs) if use_feasible_start else None
    initial_observed = perf_counter()
    if initial_route is not None and (deadline is None or initial_observed >= deadline):
        raise RuntimeError("The feasible start was not ready within the search deadline")
    size = len(xy)
    pairs = (size - 1) // 2
    manager = pywrapcp.RoutingIndexManager(size, 1, 0)
    model = pywrapcp.RoutingModel(manager)
    model.SetArcCostEvaluatorOfAllVehicles(model.RegisterTransitMatrix(costs.tolist()))
    model.AddConstantDimension(1, size, True, "VisitOrder")
    order = model.GetDimensionOrDie("VisitOrder")
    solver = model.solver()
    for pickup in range(1, pairs + 1):
        p = manager.NodeToIndex(pickup)
        d = manager.NodeToIndex(pickup + pairs)
        model.AddPickupAndDelivery(p, d)
        solver.Add(order.CumulVar(p) < order.CumulVar(d))

    best = None
    best_route = None
    trace = []
    count = 0
    marker = None
    marker_at = 0
    finished_by_plateau = False
    source = "native_tour"
    if initial_route is not None:
        best = int(costs[np.asarray(initial_route[:-1]), np.asarray(initial_route[1:])].sum())
        best_route = initial_route
        trace.append([0, best, initial_observed - started])
        source = "initial_tour"

    def found_solution():
        nonlocal best, best_route, count, marker, marker_at, finished_by_plateau, source
        now = perf_counter()
        if deadline is not None and now >= deadline:
            solver.FinishCurrentSearch()
            return
        count += 1
        cost = model.CostVar().Value()
        if best is None or cost < best:
            index = model.Start(0)
            candidate = []
            while not model.IsEnd(index):
                candidate.append(manager.IndexToNode(index))
                index = model.NextVar(index).Value()
            candidate.append(0)
            observed = perf_counter() if deadline is not None else now
            if deadline is not None and observed >= deadline:
                solver.FinishCurrentSearch()
                return
            best, best_route = cost, candidate
            source = "native_tour"
            trace.append([count, cost, observed - started])
        if deadline is not None:
            return
        if marker is None or meaningful_gain(marker, best):
            marker = best
            marker_at = count
        if count - marker_at >= OR_STALL_SOLUTIONS:
            finished_by_plateau = True
            solver.FinishCurrentSearch()

    model.AddAtSolutionCallback(found_solution)
    parameters = pywrapcp.DefaultRoutingSearchParameters()
    parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    assignment = None
    if initial_route is not None and perf_counter() < deadline:
        model.CloseModelWithParameters(parameters)
        assignment = model.ReadAssignmentFromRoutes([initial_route[1:-1]], True)
        if assignment is None or assignment.ObjectiveValue() != best:
            raise ValueError("OR-Tools rejected the precedence-feasible starting tour")
    if deadline is None:
        parameters.solution_limit = OR_MAX_SOLUTIONS
        solution = model.SolveWithParameters(parameters)
    else:
        remaining_ms = floor(1000 * (deadline - perf_counter()))
        solution = None
        if remaining_ms > 0:
            parameters.time_limit.FromMilliseconds(remaining_ms)
            if assignment is None:
                solution = model.SolveWithParameters(parameters)
            else:
                solution = model.SolveFromAssignmentWithParameters(assignment, parameters)
    stopped = perf_counter()
    if best_route is None or (deadline is None and solution is None):
        raise RuntimeError(f"OR-Tools returned no feasible route (status {model.status()})")
    if ((deadline is None and solution.ObjectiveValue() != best)
            or costs[np.asarray(best_route[:-1]), np.asarray(best_route[1:])].sum() != best):
        raise ValueError("OR-Tools tour disagrees with the recorded incumbent")
    length = valid_length(xy, best_route)
    lower = one_tree_lower_bound(matrix)
    if length + 1e-9 < lower:
        raise ValueError("OR-Tools route is shorter than the one-tree bound")
    reason = "plateau" if finished_by_plateau else "solution_limit" if count >= OR_MAX_SOLUTIONS else "solver_finished"
    if deadline is not None:
        reason = "wall_deadline" if stopped >= deadline - 0.002 else "solver_finished"
    return dict(canonical_route=best_route, length=length, best_found_seconds=trace[-1][2],
                best_time_source="solution_callback", search_work=count, work_unit="solutions",
                stop_reason=reason, incumbent_trace=trace, routing_status=model.status(), lower_bound=lower,
                solver_wall_seconds=stopped - started, incumbent_source=source)


def solve_case(method, binary, binary_hash, cpu, group, item):
    index, xy = item
    import_module("lkh_reference" if method == "LKH-3" else "reference")
    started = perf_counter()
    coordinates = xy.astype(np.float64, copy=False)
    row = dict(group=group, method=method, case_id=f"{group}-{index:05d}",
               instance_sha256=instance_hash(coordinates), customers=len(coordinates) - 1,
               worker_cpu=cpu, search_protocol=PROTOCOL)
    if method == "LKH-3":
        row.update(version="3.0.6", binary_sha256=binary_hash)
    else:
        row["version"] = "9.14.6206"
    try:
        result = solve_lkh(binary, coordinates, started) if method == "LKH-3" else solve_ortools(coordinates, started)
    except (RuntimeError, ValueError) as error:
        result = dict(canonical_route=None, length=None, status=f"{type(error).__name__}: {error}")
    row.update(result, end_to_end_seconds=perf_counter() - started)
    return index, row
