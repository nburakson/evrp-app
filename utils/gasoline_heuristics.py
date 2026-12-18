"""Distance-only Tabu and ALNS solvers for gasoline vehicle routing."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

import numpy as np

MAX_ROUTE_MIN = 9 * 60


def _route_metrics(route: List[int], data: dict) -> Tuple[float, float, float, float]:
    D = np.asarray(data["distance_km"], dtype=float)
    T = np.asarray(data["time_min"], dtype=float)
    demand = np.asarray(data["demand_desi"], dtype=float)
    service = np.asarray(data.get("service_min", np.zeros(len(demand))), dtype=float)
    depot = int(data.get("depot", 0))

    if not route:
        return 0.0, 0.0, 0.0, 0.0

    distance = 0.0
    duration = 0.0
    load = 0.0
    previous = depot
    for customer in route:
        distance += float(D[previous, customer])
        duration += float(T[previous, customer]) + float(service[customer])
        load += float(demand[customer])
        previous = customer
    distance += float(D[previous, depot])
    duration += float(T[previous, depot])
    fuel = distance * float(data.get("fuel_liters_per_100km", 0.0)) / 100.0
    return distance, duration, load, fuel


def _feasible(route: List[int], data: dict) -> bool:
    _, duration, load, fuel = _route_metrics(route, data)
    capacity = float(data.get("vehicle_cap_desi", float("inf")))
    tank = float(data.get("fuel_tank_liters", 0.0))
    return (
        load <= capacity + 1e-9
        and duration <= MAX_ROUTE_MIN + 1e-9
        and (tank <= 0.0 or fuel <= tank + 1e-9)
    )


def _distance(routes: List[List[int]], data: dict) -> float:
    return sum(_route_metrics(route, data)[0] for route in routes)


def _split_sequence(sequence: List[int], data: dict) -> Tuple[List[List[int]], int]:
    vehicle_count = int(data["num_vehicles"])
    routes: List[List[int]] = []
    current: List[int] = []
    unserved = 0

    for customer in sequence:
        candidate = current + [customer]
        if current and not _feasible(candidate, data):
            routes.append(current)
            current = []
            candidate = [customer]
        if _feasible(candidate, data):
            current = candidate
        else:
            unserved += 1
    if current:
        routes.append(current)

    if len(routes) > vehicle_count:
        unserved += sum(len(route) for route in routes[vehicle_count:])
        routes = routes[:vehicle_count]
    routes.extend([[] for _ in range(vehicle_count - len(routes))])
    return routes, unserved


def _score(sequence: List[int], data: dict) -> float:
    routes, unserved = _split_sequence(sequence, data)
    return _distance(routes, data) + 1_000_000.0 * unserved


def solve_with_gasoline_tabu(
    data: dict,
    iterations: int = 500,
    tabu_tenure: int = 20,
    seed: int = 42,
) -> Dict[str, object]:
    """Tabu Search minimizing total road distance without EV energy checks."""
    rng = random.Random(int(seed))
    sequence = list(range(1, int(np.asarray(data["distance_km"]).shape[0])))
    rng.shuffle(sequence)
    best_sequence = sequence[:]
    best_score = _score(sequence, data)
    current_score = best_score
    tabu: Dict[Tuple[int, int], int] = {}

    for iteration in range(max(1, int(iterations))):
        candidates = []
        for _ in range(min(80, max(10, len(sequence) * 2))):
            if len(sequence) < 2:
                break
            first, second = sorted(rng.sample(range(len(sequence)), 2))
            candidate = sequence[:]
            candidate[first], candidate[second] = candidate[second], candidate[first]
            move = (candidate[first], candidate[second])
            candidate_score = _score(candidate, data)
            if tabu.get(move, -1) > iteration and candidate_score >= best_score:
                continue
            candidates.append((candidate_score, candidate, move))

        if not candidates:
            continue
        current_score, sequence, move = min(candidates, key=lambda item: item[0])
        tabu[move] = iteration + max(1, int(tabu_tenure))
        if current_score < best_score:
            best_score = current_score
            best_sequence = sequence[:]

    routes, unserved = _split_sequence(best_sequence, data)
    return {
        "routes": routes,
        "best_distance": _distance(routes, data),
        "served_customers": len(best_sequence) - unserved,
        "unserved_customers": unserved,
        "objective": "distance",
        "log": f"Benzinli Tabu tamamlandı. Mesafe: {_distance(routes, data):.2f} km",
    }


def solve_with_gasoline_alns(
    data: dict,
    iterations: int = 600,
    destroy_rate: float = 0.2,
    seed: int = 42,
) -> Dict[str, object]:
    """ALNS minimizing total road distance without EV energy checks."""
    rng = random.Random(int(seed))
    current = list(range(1, int(np.asarray(data["distance_km"]).shape[0])))
    rng.shuffle(current)
    best = current[:]
    best_score = _score(best, data)
    temperature = max(1.0, best_score * 0.02)
    destroy_count = max(1, int(len(current) * float(destroy_rate)))

    for _ in range(max(1, int(iterations))):
        removed = rng.sample(current, min(destroy_count, len(current)))
        remaining = [customer for customer in current if customer not in removed]
        rng.shuffle(removed)
        for customer in removed:
            insertion_scores = []
            for position in range(len(remaining) + 1):
                candidate = remaining[:position] + [customer] + remaining[position:]
                insertion_scores.append((_score(candidate, data), position))
            _, position = min(insertion_scores, key=lambda item: item[0])
            remaining.insert(position, customer)

        candidate_score = _score(remaining, data)
        current_score = _score(current, data)
        if candidate_score <= current_score or rng.random() < math.exp((current_score - candidate_score) / max(1e-9, temperature)):
            current = remaining
        if candidate_score < best_score:
            best = remaining[:]
            best_score = candidate_score
        temperature *= 0.995

    routes, unserved = _split_sequence(best, data)
    return {
        "routes": routes,
        "best_distance": _distance(routes, data),
        "served_customers": len(best) - unserved,
        "unserved_customers": unserved,
        "objective": "distance",
        "log": f"Benzinli ALNS tamamlandı. Mesafe: {_distance(routes, data):.2f} km",
    }


def solve_with_gasoline_multitrip(
    routes: List[List[int]],
    data: dict,
    depot_service_min: float = 0.0,
) -> Dict[str, object]:
    """Merge feasible gasoline routes into vehicles making multiple trips."""
    capacity = float(data.get("vehicle_cap_desi", float("inf")))
    tank = float(data.get("fuel_tank_liters", 0.0))
    vehicle_limit = int(data.get("num_vehicles", len(routes)))
    vehicles: List[Dict[str, object]] = []

    for trip_index, route in enumerate(routes):
        if not route:
            continue
        _, trip_time, trip_load, trip_fuel = _route_metrics(route, data)
        if trip_load > capacity + 1e-9 or trip_time > MAX_ROUTE_MIN + 1e-9:
            continue

        best_vehicle = None
        best_delta = float("inf")
        for vehicle_index, vehicle in enumerate(vehicles):
            candidate_time = float(vehicle["time_min"]) + float(depot_service_min) + trip_time
            candidate_fuel = float(vehicle["fuel_liters"]) + trip_fuel
            if candidate_time > MAX_ROUTE_MIN + 1e-9:
                continue
            if tank > 0.0 and candidate_fuel > tank + 1e-9:
                continue
            delta = candidate_time + candidate_fuel
            if delta < best_delta:
                best_delta = delta
                best_vehicle = vehicle_index

        if best_vehicle is None:
            if len(vehicles) >= vehicle_limit:
                continue
            vehicles.append({
                "vehicle_id": len(vehicles) + 1,
                "trips": [],
                "route": [],
                "time_min": 0.0,
                "fuel_liters": 0.0,
                "distance_km": 0.0,
                "load_desi": 0.0,
            })
            best_vehicle = len(vehicles) - 1

        vehicle = vehicles[best_vehicle]
        vehicle["trips"].append({
            "trip_id": trip_index + 1,
            "route": list(route),
            "distance_km": _route_metrics(route, data)[0],
            "time_min": trip_time,
            "load_desi": trip_load,
            "fuel_liters": trip_fuel,
        })
        if vehicle["route"]:
            vehicle["route"].append(int(data.get("depot", 0)))
        vehicle["route"].extend(route)
        vehicle["time_min"] += trip_time + (depot_service_min if len(vehicle["trips"]) > 1 else 0.0)
        vehicle["fuel_liters"] += trip_fuel
        vehicle["distance_km"] += _route_metrics(route, data)[0]
        vehicle["load_desi"] = max(float(vehicle["load_desi"]), trip_load)

    served = sum(len(trip["route"]) for vehicle in vehicles for trip in vehicle["trips"])
    return {
        "vehicles": vehicles,
        "routes": [vehicle["route"] for vehicle in vehicles],
        "served_customers": served,
        "used_vehicles": len(vehicles),
        "total_distance": sum(float(vehicle["distance_km"]) for vehicle in vehicles),
        "objective": "distance",
    }
