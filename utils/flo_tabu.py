# utils/flo_tabu.py
"""Custom Tabu Search solver for the Flo Günlük Planlama page.

Operates purely on plain numpy arrays / lists (no Streamlit, no knowledge of
utils/flo_planner.py) so it can be unit-tested in isolation and reused by
other callers. Node numbering convention (shared with utils/flo_planner.py):
    node 0            -> depot
    node 1..n          -> orders, indexing into the arrays passed in

A "solution" is `vehicles: list[list[list[int]]]`:
    vehicles[v]            -> list of trips for vehicle v
    vehicles[v][t]          -> list of order-nodes visited in that trip, in order
A trip implicitly starts and ends at the depot (node 0).
"""

import copy
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class FloTabuParams:
    time_limit_s: float = 60.0
    max_iterations: int = 3000
    moves_per_iteration: int = 25
    tabu_tenure_min: int = 10
    tabu_tenure_max: int = 20
    reduction_patience: int = 60
    seed: int = 42
    late_weight_init: float = 50.0
    overload_weight_init: float = 2000.0
    overtime_weight_init: float = 50.0
    weight_growth: float = 1.08
    weight_shrink: float = 0.95


# ---------------------------------------------------------------------------
# Simulation helpers (hour-dependent travel time, waiting, lateness)
# ---------------------------------------------------------------------------

def _resolve_hour_matrix(T_by_hour: Dict[int, np.ndarray], minute_of_day: float) -> np.ndarray:
    hour = int(minute_of_day // 60)
    keys = sorted(T_by_hour.keys())
    nearest = min(keys, key=lambda h: abs(h - hour))
    return T_by_hour[nearest]


def _simulate_trip(trip, depart_time, D, T_by_hour, window_lo, window_hi, service_min, demand):
    t = depart_time
    prev = 0
    load = 0.0
    km = 0.0
    late_total = 0.0
    for node in trip:
        Tm = _resolve_hour_matrix(T_by_hour, t)
        travel = float(Tm[prev, node])
        arr = t + travel
        wait = max(0.0, window_lo[node] - arr)
        actual_arr = arr + wait
        late = max(0.0, actual_arr - window_hi[node])
        late_total += late
        dep = actual_arr + float(service_min[node])
        load += float(demand[node])
        km += float(D[prev, node])
        prev = node
        t = dep
    Tm = _resolve_hour_matrix(T_by_hour, t)
    travel = float(Tm[prev, 0])
    km += float(D[prev, 0])
    end_time = t + travel
    return dict(end_time=end_time, total_km=km, total_load=load, late_minutes_total=late_total)


def _simulate_vehicle(trips, D, T_by_hour, window_lo, window_hi, service_min, demand,
                       shift_start, shift_end, reload_minutes, capacity_desi):
    t = shift_start
    trip_results = []
    overload_total = 0.0
    for trip in trips:
        if not trip:
            continue
        res = _simulate_trip(trip, t, D, T_by_hour, window_lo, window_hi, service_min, demand)
        res["overload"] = max(0.0, res["total_load"] - capacity_desi)
        overload_total += res["overload"]
        trip_results.append(res)
        t = res["end_time"] + reload_minutes
    overtime_total = max(0.0, trip_results[-1]["end_time"] - shift_end) if trip_results else 0.0
    return trip_results, overtime_total, overload_total


def _vehicle_metrics(trips, problem_arrays):
    (D, T_by_hour, window_lo, window_hi, service_min, demand, capacity_desi,
     shift_start, shift_end, reload_minutes) = problem_arrays
    trips = [t for t in trips if t]
    if not trips:
        return dict(km=0.0, late=0.0, overload=0.0, overtime=0.0, used=False)
    trip_results, overtime, overload = _simulate_vehicle(
        trips, D, T_by_hour, window_lo, window_hi, service_min, demand,
        shift_start, shift_end, reload_minutes, capacity_desi,
    )
    km = sum(r["total_km"] for r in trip_results)
    late = sum(r["late_minutes_total"] for r in trip_results)
    return dict(km=km, late=late, overload=overload, overtime=overtime, used=True)


def _evaluate_vehicle_feasible(trips, problem_arrays):
    m = _vehicle_metrics(trips, problem_arrays)
    feasible = m["late"] <= 1e-6 and m["overload"] <= 1e-6 and m["overtime"] <= 1e-6
    return m["km"], feasible, m


def _solution_cost(metrics: List[dict], weights: dict):
    used = sum(1 for m in metrics if m["used"])
    km = sum(m["km"] for m in metrics)
    late = sum(m["late"] for m in metrics)
    overload = sum(m["overload"] for m in metrics)
    overtime = sum(m["overtime"] for m in metrics)
    hard = used * 1e6 + km
    soft = weights["late"] * late + weights["overload"] * overload + weights["overtime"] * overtime
    feasible = late <= 1e-6 and overload <= 1e-6 and overtime <= 1e-6
    return hard + soft, feasible, hard


# ---------------------------------------------------------------------------
# Construction: greedy insertion sorted by window start
# ---------------------------------------------------------------------------

def _greedy_construct(order_nodes, fleet_size, problem_arrays):
    window_lo = problem_arrays[2]
    order_nodes_sorted = sorted(order_nodes, key=lambda n: window_lo[n])
    vehicles: List[List[List[int]]] = []
    dropped = []

    for node in order_nodes_sorted:
        best = None  # (km, v_idx, mode)

        for v_idx, trips in enumerate(vehicles):
            if not trips:
                continue
            last_trip = trips[-1]
            candidate = trips[:-1] + [last_trip + [node]]
            km, feasible, _ = _evaluate_vehicle_feasible(candidate, problem_arrays)
            if feasible and (best is None or km < best[0]):
                best = (km, v_idx, "append")

        if best is None:
            for v_idx, trips in enumerate(vehicles):
                candidate = trips + [[node]]
                km, feasible, _ = _evaluate_vehicle_feasible(candidate, problem_arrays)
                if feasible and (best is None or km < best[0]):
                    best = (km, v_idx, "newtrip")

        if best is not None:
            _, v_idx, mode = best
            if mode == "append":
                vehicles[v_idx][-1] = vehicles[v_idx][-1] + [node]
            else:
                vehicles[v_idx] = vehicles[v_idx] + [[node]]
        elif len(vehicles) < fleet_size:
            vehicles.append([[node]])
        else:
            dropped.append(node)

    return vehicles, dropped


# ---------------------------------------------------------------------------
# Local search moves: relocate, swap, intra-trip 2-opt, inter-trip 2-opt*
# ---------------------------------------------------------------------------

def _random_move(vehicles, rng):
    nonempty_trips = [
        (v, t) for v, trips in enumerate(vehicles) for t, trip in enumerate(trips) if trip
    ]
    if not nonempty_trips:
        return None

    move_type = rng.choice(["relocate", "swap", "intra2opt", "inter2opt"])

    if move_type == "relocate":
        v1, t1 = rng.choice(nonempty_trips)
        trip1 = vehicles[v1][t1]
        pos1 = rng.randrange(len(trip1))
        node = trip1[pos1]

        v2 = rng.randrange(len(vehicles))
        trips2 = vehicles[v2]

        if not trips2 or rng.random() < 0.15:
            return {
                "type": "relocate", "v1": v1, "t1": t1, "pos1": pos1, "v2": v2, "t2": -1,
                "affected_vehicles": {v1, v2}, "tabu_keys": [(node, (v1, t1))],
            }

        t2 = rng.randrange(len(trips2))
        base_len = len(trips2[t2])
        if v1 == v2 and t1 == t2:
            base_len = max(0, base_len - 1)
        pos2 = rng.randrange(base_len + 1)
        return {
            "type": "relocate", "v1": v1, "t1": t1, "pos1": pos1, "v2": v2, "t2": t2, "pos2": pos2,
            "affected_vehicles": {v1, v2}, "tabu_keys": [(node, (v1, t1))],
        }

    if move_type == "swap":
        (v1, t1) = rng.choice(nonempty_trips)
        (v2, t2) = rng.choice(nonempty_trips)
        trip1 = vehicles[v1][t1]
        trip2 = vehicles[v2][t2]
        pos1 = rng.randrange(len(trip1))
        pos2 = rng.randrange(len(trip2))
        if v1 == v2 and t1 == t2 and pos1 == pos2:
            return None
        node_a = trip1[pos1]
        node_b = trip2[pos2]
        return {
            "type": "swap", "v1": v1, "t1": t1, "pos1": pos1, "v2": v2, "t2": t2, "pos2": pos2,
            "affected_vehicles": {v1, v2},
            "tabu_keys": [(node_a, (v1, t1)), (node_b, (v2, t2))],
        }

    if move_type == "intra2opt":
        candidates = [(v, t) for v, t in nonempty_trips if len(vehicles[v][t]) >= 2]
        if not candidates:
            return None
        v, t = rng.choice(candidates)
        trip = vehicles[v][t]
        i, j = sorted(rng.sample(range(len(trip)), 2))
        if i == j:
            return None
        return {"type": "intra2opt", "v": v, "t": t, "i": i, "j": j,
                "affected_vehicles": {v}, "tabu_keys": []}

    # inter-trip 2-opt*
    if len(nonempty_trips) < 2:
        return None
    (v1, t1), (v2, t2) = rng.sample(nonempty_trips, 2)
    trip1 = vehicles[v1][t1]
    trip2 = vehicles[v2][t2]
    c1 = rng.randrange(len(trip1) + 1)
    c2 = rng.randrange(len(trip2) + 1)
    return {
        "type": "inter2opt", "v1": v1, "t1": t1, "c1": c1, "v2": v2, "t2": t2, "c2": c2,
        "affected_vehicles": {v1, v2}, "tabu_keys": [],
    }


def _apply_move_inplace(vehicles, move):
    mtype = move["type"]

    if mtype == "relocate":
        v1, t1, pos1 = move["v1"], move["t1"], move["pos1"]
        node = vehicles[v1][t1].pop(pos1)
        v2, t2 = move["v2"], move["t2"]
        if t2 == -1:
            vehicles[v2].append([node])
        else:
            vehicles[v2][t2].insert(move["pos2"], node)

    elif mtype == "swap":
        v1, t1, pos1 = move["v1"], move["t1"], move["pos1"]
        v2, t2, pos2 = move["v2"], move["t2"], move["pos2"]
        a = vehicles[v1][t1][pos1]
        b = vehicles[v2][t2][pos2]
        vehicles[v1][t1][pos1] = b
        vehicles[v2][t2][pos2] = a

    elif mtype == "intra2opt":
        v, t, i, j = move["v"], move["t"], move["i"], move["j"]
        trip = vehicles[v][t]
        trip[i:j + 1] = list(reversed(trip[i:j + 1]))

    elif mtype == "inter2opt":
        v1, t1, c1 = move["v1"], move["t1"], move["c1"]
        v2, t2, c2 = move["v2"], move["t2"], move["c2"]
        trip1 = vehicles[v1][t1]
        trip2 = vehicles[v2][t2]
        new1 = trip1[:c1] + trip2[c2:]
        new2 = trip2[:c2] + trip1[c1:]
        vehicles[v1][t1] = new1
        vehicles[v2][t2] = new2


# ---------------------------------------------------------------------------
# Vehicle-count reduction: drop the vehicle with fewest stops, try to
# reinsert all of its stops elsewhere; keep the change only if feasible.
# ---------------------------------------------------------------------------

def _try_vehicle_reduction(vehicles, metrics, problem_arrays, weights, rng):
    window_lo = problem_arrays[2]
    nonempty = [v for v, trips in enumerate(vehicles) if any(trips)]
    if len(nonempty) <= 1:
        return vehicles, metrics, False

    victim = min(nonempty, key=lambda v: sum(len(t) for t in vehicles[v]))
    nodes_to_reinsert = sorted(
        (n for trip in vehicles[victim] for n in trip), key=lambda n: window_lo[n]
    )
    if not nodes_to_reinsert:
        return vehicles, metrics, False

    trial = [[list(t) for t in trips] for trips in vehicles]
    trial[victim] = []

    for node in nodes_to_reinsert:
        best = None
        for v_idx, trips in enumerate(trial):
            if v_idx == victim or not trips:
                continue
            for t_idx in range(len(trips)):
                for pos in range(len(trips[t_idx]) + 1):
                    candidate = trips[t_idx][:pos] + [node] + trips[t_idx][pos:]
                    test_trips = trips[:t_idx] + [candidate] + trips[t_idx + 1:]
                    km, feasible, _ = _evaluate_vehicle_feasible(test_trips, problem_arrays)
                    if feasible and (best is None or km < best[0]):
                        best = (km, v_idx, t_idx, pos)
        if best is None:
            return vehicles, metrics, False
        _, v_idx, t_idx, pos = best
        trips = trial[v_idx]
        trips[t_idx] = trips[t_idx][:pos] + [node] + trips[t_idx][pos:]

    new_metrics = [_vehicle_metrics(trips, problem_arrays) for trips in trial]
    _, feasible, _ = _solution_cost(new_metrics, weights)
    if feasible:
        return trial, new_metrics, True
    return vehicles, metrics, False


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_flo_tabu_search(
    D: np.ndarray,
    T_by_hour: Dict[int, np.ndarray],
    window_lo: np.ndarray,
    window_hi: np.ndarray,
    service_min: np.ndarray,
    demand: np.ndarray,
    sides: List[str],
    order_ids: List[Optional[int]],
    capacity_desi: float,
    shift_start_min: float,
    shift_end_min: float,
    fleet_size: int,
    reload_minutes: float,
    params: Optional[FloTabuParams] = None,
) -> dict:
    """Solve one region/date VRPTW-with-reload sub-problem with custom Tabu Search.

    Arrays are indexed 0..n where 0 is the depot and 1..n are orders, matching
    `D`'s/`T_by_hour`'s row/col ordering. Returns
    {"vehicles": [[trip,...], ...], "dropped": [order_id,...], "warnings": [...]}.
    """
    params = params or FloTabuParams()
    rng = random.Random(params.seed)

    n = len(order_ids) - 1
    order_nodes = list(range(1, n + 1))
    if not order_nodes:
        return {"vehicles": [], "dropped": [], "warnings": []}

    problem_arrays = (
        D, T_by_hour, window_lo, window_hi, service_min, demand, capacity_desi,
        shift_start_min, shift_end_min, reload_minutes,
    )

    vehicles, dropped = _greedy_construct(order_nodes, fleet_size, problem_arrays)
    metrics = [_vehicle_metrics(trips, problem_arrays) for trips in vehicles]

    weights = dict(
        late=params.late_weight_init, overload=params.overload_weight_init,
        overtime=params.overtime_weight_init,
    )

    cur_cost, cur_feasible, cur_hard = _solution_cost(metrics, weights)
    best_hard = cur_hard if cur_feasible else float("inf")
    best_feasible_vehicles = copy.deepcopy(vehicles) if cur_feasible else None

    tabu: Dict[tuple, int] = {}
    non_improving = 0
    start_t = time.time()
    it = 0

    while it < params.max_iterations and (time.time() - start_t) < params.time_limit_s:
        it += 1
        best_move = None
        best_move_payload = None
        best_move_cost = cur_cost

        for _ in range(params.moves_per_iteration):
            move = _random_move(vehicles, rng)
            if move is None:
                continue

            candidate = copy.deepcopy(vehicles)
            _apply_move_inplace(candidate, move)

            new_metrics = list(metrics)
            for v in move["affected_vehicles"]:
                new_metrics[v] = _vehicle_metrics(candidate[v], problem_arrays)

            new_cost, new_feasible, new_hard = _solution_cost(new_metrics, weights)

            is_tabu = any(tabu.get(k, 0) > it for k in move["tabu_keys"])
            aspiration = new_feasible and new_hard < best_hard - 1e-9
            if is_tabu and not aspiration:
                continue

            if new_cost < best_move_cost:
                best_move_cost = new_cost
                best_move = move
                best_move_payload = (candidate, new_metrics, new_cost, new_feasible, new_hard)

        improved = False
        if best_move is not None:
            vehicles, metrics, cur_cost, cur_feasible, cur_hard = best_move_payload
            tenure = rng.randint(params.tabu_tenure_min, params.tabu_tenure_max)
            for k in best_move["tabu_keys"]:
                tabu[k] = it + tenure

            if cur_feasible and cur_hard < best_hard - 1e-9:
                best_hard = cur_hard
                best_feasible_vehicles = copy.deepcopy(vehicles)
                improved = True

        non_improving = 0 if improved else non_improving + 1

        any_late = any(m["late"] > 1e-9 for m in metrics)
        any_overload = any(m["overload"] > 1e-9 for m in metrics)
        any_overtime = any(m["overtime"] > 1e-9 for m in metrics)
        weights["late"] *= params.weight_growth if any_late else params.weight_shrink
        weights["overload"] *= params.weight_growth if any_overload else params.weight_shrink
        weights["overtime"] *= params.weight_growth if any_overtime else params.weight_shrink
        for k in weights:
            weights[k] = max(1.0, min(weights[k], 1e7))

        if non_improving >= params.reduction_patience:
            non_improving = 0
            vehicles, metrics, _ = _try_vehicle_reduction(vehicles, metrics, problem_arrays, weights, rng)
            cur_cost, cur_feasible, cur_hard = _solution_cost(metrics, weights)
            if cur_feasible and cur_hard < best_hard - 1e-9:
                best_hard = cur_hard
                best_feasible_vehicles = copy.deepcopy(vehicles)

    warnings = []
    final_vehicles = best_feasible_vehicles
    if final_vehicles is None:
        final_vehicles = vehicles
        warnings.append(
            "Zaman/iterasyon limiti içinde tam uygun (feasible) bir çözüm bulunamadı; "
            "en iyi bulunan çözüm döndürülüyor."
        )

    vehicles_out = [
        [list(trip) for trip in trips if trip]
        for trips in final_vehicles if any(trips)
    ]

    return {
        "vehicles": vehicles_out,
        "dropped": [order_ids[n] for n in dropped],
        "warnings": warnings,
    }
