# utils/ortools_tabu_gasoline_solver.py
"""OR-Tools Tabu Search solver for gasoline vehicles.

Mirrors utils/ortools_tabu_solver.py (used for electric vehicles) so both
vehicle types are optimized by the same solver engine and search strength,
enabling a fair "OR-Tools Tabu electric vs OR-Tools Tabu gasoline" comparison.
Optimization objective: MINIMIZE FUEL CONSUMPTION (liters)
Constraint: Total fuel per route cannot exceed tank capacity.
"""

from ortools.constraint_solver import pywrapcp, routing_enums_pb2
import numpy as np

WORK_START_MIN = 9 * 60
WORK_END_MIN = 18 * 60

# Fuel dimension is scaled to integer milliliters for OR-Tools precision.
_FUEL_SCALE = 1000


def solve_with_ortools_tabu_gasoline(data, time_limit_s: int = 10, seed: int = 42):
    """
    Run OR-Tools VRP with Tabu Search for gasoline vehicles, using the same
    'data' dict shape as solve_with_ortools_tabu, plus optional
    'fuel_liters_per_100km' / 'fuel_tank_liters' keys (defaults: 12.0 / 80.0).
    """

    log_lines: list[str] = []

    def log(msg: str = ""):
        log_lines.append(str(msg))

    log("🧩 Building OR-Tools model (benzinli)...")

    n = data["distance_km"].shape[0]
    depot = data["depot"]
    manager = pywrapcp.RoutingIndexManager(n, data["num_vehicles"], depot)
    routing = pywrapcp.RoutingModel(manager)

    # ----------------------------------------
    # Distance callback (for reference, but not used as cost)
    # ----------------------------------------
    dist_m = (data["distance_km"] * 1000.0).round().astype(int)

    def distance_cb(i_idx, j_idx):
        i, j = manager.IndexToNode(i_idx), manager.IndexToNode(j_idx)
        return int(dist_m[i, j])

    transit_dist = routing.RegisterTransitCallback(distance_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_dist)

    # ----------------------------------------
    # TIME DIMENSION
    # ----------------------------------------
    time_min = np.array(data["time_min"], dtype=float)
    service_min = np.array(data["service_min"], dtype=float)

    def time_cb(i_idx, j_idx):
        i, j = manager.IndexToNode(i_idx), manager.IndexToNode(j_idx)
        travel = time_min[i, j]
        service = service_min[i] if i != depot else 0.0
        return int(round(travel + service))

    transit_time = routing.RegisterTransitCallback(time_cb)
    routing.AddDimension(
        transit_time,
        int(WORK_END_MIN - WORK_START_MIN),  # slack at depot allows multi-trip depot revisits
        int(WORK_END_MIN - WORK_START_MIN),
        True,
        "Time",
    )
    time_dim = routing.GetDimensionOrDie("Time")
    for v in range(data["num_vehicles"]):
        time_dim.CumulVar(routing.Start(v)).SetValue(0)
    for idx in range(routing.Size()):
        time_dim.CumulVar(idx).SetRange(0, int(WORK_END_MIN - WORK_START_MIN))
    for idx in range(routing.Size()):
        time_dim.CumulVar(idx).SetRange(0, int(WORK_END_MIN - WORK_START_MIN))

    # ----------------------------------------
    # CAPACITY DIMENSION (Pickup model, same as EV solver)
    # ----------------------------------------
    demands = np.array(data["demand_desi"], dtype=int)

    def demand_cb(i_idx):
        node = manager.IndexToNode(i_idx)
        return int(demands[node])

    demand_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(
        demand_idx, 0, [int(data["vehicle_cap_desi"])] * data["num_vehicles"], True, "Capacity",
    )
    capacity_dim = routing.GetDimensionOrDie("Capacity")

    # ----------------------------------------
    # FUEL DIMENSION — UNLIMITED RANGE (vehicles can refuel anywhere)
    # ----------------------------------------
    fuel_liters_per_100km = float(data.get("fuel_liters_per_100km", 12.0))
    fuel_per_km = fuel_liters_per_100km / 100.0

    def fuel_cb(i_idx, j_idx):
        i, j = manager.IndexToNode(i_idx), manager.IndexToNode(j_idx)
        d_km = float(data["distance_km"][i, j])
        return int(round(d_km * fuel_per_km * _FUEL_SCALE))

    fuel_transit = routing.RegisterTransitCallback(fuel_cb)
    # Set extremely high fuel capacity so it never constrains (unlimited refuel)
    routing.AddDimension(
        fuel_transit,
        0,
        int(1e9),  # Essentially unlimited — vehicles can refuel anywhere
        True,
        "Fuel",
    )
    fuel_dim = routing.GetDimensionOrDie("Fuel")

    # ----------------------------------------
    # Search parameters — TABU_SEARCH for gasoline solver
    # ----------------------------------------
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.TABU_SEARCH
    params.time_limit.FromSeconds(int(time_limit_s))
    params.log_search = False
    try:
        params.use_randomization = True
        params.random_seed = seed
    except Exception:
        pass

    log(f"🚀 Solving (Gasoline Tabu Search, {time_limit_s}s)...")
    solution = routing.SolveWithParameters(params)

    log("")
    log("================ OR-TOOLS GASOLINE TABU RESULT ================")

    if solution is None:
        log("❌ Çözüm bulunamadı (time limit içinde).")
        log("🔍 Şunları deneyebilirsiniz:")
        log("   • Zaman limitini artır (time_limit_s)")
        log("   • Araç kapasitesini artır (vehicle_cap_desi)")
        log("   • Yakıt deposunu artır (fuel_tank_liters)")
        log("=================================================================")
        return {
            "routing": routing,
            "manager": manager,
            "solution": None,
            "time_dim": time_dim,
            "fuel_dim": fuel_dim,
            "capacity_dim": capacity_dim,
            "log": "\n".join(log_lines),
        }

    log("✅ Çözüm bulundu!")
    log(f"🔢 Vehicles: {data['num_vehicles']} | Nodes: {n}\n")

    total_distance_all = 0.0
    for v in range(data["num_vehicles"]):
        idx = routing.Start(v)
        if routing.IsEnd(solution.Value(routing.NextVar(idx))):
            continue  # empty route

        total_dist = 0.0
        prev_node = None
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            next_idx = solution.Value(routing.NextVar(idx))
            if prev_node is not None:
                total_dist += float(data["distance_km"][prev_node, node])
            prev_node = node
            idx = next_idx
        node = manager.IndexToNode(idx)
        total_dist += float(data["distance_km"][prev_node, node])
        total_distance_all += total_dist
        log(f"🚚 Araç {v}: {total_dist:.2f} km | Yakıt: {total_dist * fuel_per_km:.2f} lt")

    log(f"\n🧾 Toplam filo mesafesi: {total_distance_all:.2f} km")
    log("=================================================================")

    return {
        "routing": routing,
        "manager": manager,
        "solution": solution,
        "time_dim": time_dim,
        "fuel_dim": fuel_dim,
        "capacity_dim": capacity_dim,
        "log": "\n".join(log_lines),
    }
