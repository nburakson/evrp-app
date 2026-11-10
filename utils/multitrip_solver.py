# utils/multitrip_solver.py
"""
Multi-trip route stacker with Tabu Search optimization.

Takes pre-computed routes from tek tur solver and optimally stacks them
into fewer vehicles while minimizing energy (EV) or distance (gasoline).

Routes are NOT re-optimized - only their assignment to vehicles is optimized.
"""

import numpy as np
from typing import List, Dict, Tuple
from copy import deepcopy
import random
from utils.data_builder import ENERGY_A, ENERGY_B


def calculate_route_metrics(route: List[int], D: np.ndarray, T: np.ndarray,
                            demand: np.ndarray, service_time: np.ndarray,
                            depot: int = 0) -> Dict[str, float]:
    """Calculate distance, time, load, and energy for a single route."""
    if not route:
        return {"distance_km": 0.0, "time_min": 0.0, "load_desi": 0.0, "energy_kwh": 0.0}

    total_dist = 0.0
    total_time = 0.0
    total_load = sum(demand[n] for n in route)
    total_energy = 0.0

    # Depot to first node
    prev = depot
    for node in route:
        total_dist += D[prev, node]
        total_time += T[prev, node]
        from_desi = demand[prev] if prev != depot else 0.0
        total_energy += ENERGY_A * D[prev, node] + ENERGY_B * from_desi
        total_time += service_time[node]
        prev = node

    # Last node back to depot
    total_dist += D[prev, depot]
    total_time += T[prev, depot]
    from_desi = demand[prev] if prev != depot else 0.0
    total_energy += ENERGY_A * D[prev, depot] + ENERGY_B * from_desi

    return {
        "distance_km": total_dist,
        "time_min": total_time,
        "load_desi": total_load,
        "energy_kwh": total_energy,
    }


def calculate_vehicle_metrics(vehicle_routes: List[int], routes: List[List[int]],
                               metrics: List[Dict]) -> Dict[str, float]:
    """Calculate total metrics for a vehicle with multiple routes."""
    total_dist = sum(metrics[idx]["distance_km"] for idx in vehicle_routes)
    total_time = sum(metrics[idx]["time_min"] for idx in vehicle_routes)
    total_load = sum(metrics[idx]["load_desi"] for idx in vehicle_routes)
    total_energy = sum(metrics[idx]["energy_kwh"] for idx in vehicle_routes)
    return {
        "distance_km": total_dist,
        "time_min": total_time,
        "load_desi": total_load,
        "energy_kwh": total_energy,
    }


def is_feasible(vehicle_routes: List[int], metrics: List[Dict],
                battery_capacity: float, vehicle_capacity: float,
                max_shift_duration: float) -> bool:
    """Check if a vehicle assignment is feasible."""
    if not vehicle_routes:
        return True

    vm = calculate_vehicle_metrics(vehicle_routes, [], metrics)

    if vm["load_desi"] > vehicle_capacity:
        return False
    if vm["time_min"] > max_shift_duration:
        return False
    if vm["energy_kwh"] > battery_capacity:
        return False

    return True


def calculate_objective(assignment: List[List[int]], metrics: List[Dict],
                       objective: str = "energy") -> float:
    """Calculate objective value for an assignment."""
    total = 0.0
    for vehicle_routes in assignment:
        if not vehicle_routes:
            continue

        if objective == "energy":
            total += sum(metrics[idx]["energy_kwh"] for idx in vehicle_routes)
        else:  # distance
            total += sum(metrics[idx]["distance_km"] for idx in vehicle_routes)

    return total


def stack_routes_optimal_tabu(
    routes: List[List[int]],
    D: np.ndarray,
    T: np.ndarray,
    demand: np.ndarray,
    service_time: np.ndarray,
    battery_capacity: float,
    vehicle_capacity: float,
    max_shift_duration: float,
    objective: str = "energy",
    depot: int = 0,
    tabu_iterations: int = 500,
    tabu_tenure: int = 10,
) -> Tuple[List[List[List[int]]], List[Dict]]:
    """
    Stack routes optimally using Tabu Search.

    Tabu Search explores the space of route-to-vehicle assignments,
    trying moves that swap routes between vehicles.

    Args:
        routes: Pre-computed routes from tek tur
        objective: "energy" for EV, "distance" for gasoline
        tabu_iterations: Number of tabu search iterations
        tabu_tenure: Size of tabu list (tenure)

    Returns:
        stacked_routes: List of vehicles, each containing list of trips
        metrics: List of vehicle metrics
    """

    if not routes:
        return [], []

    # Calculate metrics for each route
    route_metrics = []
    for route in routes:
        metrics = calculate_route_metrics(route, D, T, demand, service_time, depot)
        route_metrics.append(metrics)

    num_routes = len(routes)

    # Initial feasible solution (greedy)
    best_assignment = []
    for route_idx in range(num_routes):
        best_assignment.append([route_idx])

    # Try to fit routes greedily
    for route_idx in range(num_routes):
        placed = False
        for v_idx in range(len(best_assignment)):
            test_assignment = best_assignment[:]
            test_assignment[v_idx] = test_assignment[v_idx] + [route_idx]

            if is_feasible(test_assignment[v_idx], route_metrics,
                          battery_capacity, vehicle_capacity, max_shift_duration):
                best_assignment[v_idx].append(route_idx)
                placed = True
                break

        if not placed:
            best_assignment.append([route_idx])

    best_cost = calculate_objective(best_assignment, route_metrics, objective)
    current_assignment = deepcopy(best_assignment)
    current_cost = best_cost

    # Tabu search
    tabu_list = set()

    for iteration in range(tabu_iterations):
        # Generate neighbors by moving a route from one vehicle to another
        best_neighbor = None
        best_neighbor_cost = float('inf')
        best_move = None

        for v_from in range(len(current_assignment)):
            if not current_assignment[v_from]:
                continue

            for route_idx in current_assignment[v_from]:
                for v_to in range(len(current_assignment)):
                    if v_from == v_to:
                        continue

                    # Try moving route_idx from v_from to v_to
                    move = (route_idx, v_from, v_to)
                    move_hash = hash(move)

                    if move_hash in tabu_list:
                        continue

                    # Create neighbor
                    neighbor = deepcopy(current_assignment)
                    neighbor[v_from].remove(route_idx)
                    neighbor[v_to].append(route_idx)

                    # Check feasibility
                    if neighbor[v_from] and not is_feasible(neighbor[v_from], route_metrics,
                                                             battery_capacity, vehicle_capacity,
                                                             max_shift_duration):
                        continue

                    if not is_feasible(neighbor[v_to], route_metrics,
                                      battery_capacity, vehicle_capacity, max_shift_duration):
                        continue

                    # Calculate cost
                    neighbor_cost = calculate_objective(neighbor, route_metrics, objective)

                    if neighbor_cost < best_neighbor_cost:
                        best_neighbor_cost = neighbor_cost
                        best_neighbor = neighbor
                        best_move = move

        # Update current solution
        if best_neighbor is not None:
            current_assignment = best_neighbor
            current_cost = best_neighbor_cost

            # Update tabu list
            if best_move:
                tabu_list.add(hash(best_move))
                if len(tabu_list) > tabu_tenure:
                    tabu_list.pop()

            # Update best solution
            if current_cost < best_cost:
                best_cost = current_cost
                best_assignment = deepcopy(current_assignment)

    # Clean up empty vehicles
    final_assignment = [v for v in best_assignment if v]

    # Format output
    stacked_routes = []
    metrics_list = []

    for v_idx, vehicle_routes in enumerate(final_assignment):
        vehicle_trips = [routes[idx] for idx in vehicle_routes]
        stacked_routes.append(vehicle_trips)

        vm = calculate_vehicle_metrics(vehicle_routes, [], route_metrics)
        metrics_list.append({
            "num_trips": len(vehicle_routes),
            "trip_indices": vehicle_routes,
            "total_distance_km": vm["distance_km"],
            "total_energy_kwh": vm["energy_kwh"],
            "total_time_min": vm["time_min"],
            "total_load_desi": vm["load_desi"],
            "num_vehicles": len(final_assignment),
        })

    return stacked_routes, metrics_list
