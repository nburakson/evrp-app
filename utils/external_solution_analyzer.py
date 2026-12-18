# utils/external_solution_analyzer.py
"""
Analyze external route solutions (from other optimizers).
Import, validate, and compare against internal solvers.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any
from utils.data_builder import ENERGY_A, ENERGY_B


def _build_coord_index(orders_df: pd.DataFrame, decimals: int) -> Dict[Tuple[float, float], int]:
    """Map rounded (lat, lon) -> 1-based node index, matching OSRM matrix build order."""
    index = {}
    for i, (_, row) in enumerate(orders_df.iterrows(), start=1):
        key = (round(float(row["Enlem"]), decimals), round(float(row["Boylam"]), decimals))
        index.setdefault(key, i)
    return index


def parse_excel_solution(
    df: pd.DataFrame, orders_df: pd.DataFrame = None
) -> Tuple[List[List[int]], Dict[str, Any]]:
    """
    Parse Excel file into routes grouped by vehicle plate (Plaka).

    Expected columns: id, Plaka, sıra, enlem, boylam, desi, ürün

    If `orders_df` (the internally loaded order table the OSRM matrix was built
    from) is given, each row is matched to its matrix node index by (enlem,
    boylam) instead of trusting the file's own 'id' column — the external
    solver's ids may not line up with our matrix indices even when it's the
    same order set. Rows with no coordinate match are dropped and reported.

    Returns:
        routes: List of routes, where routes[v] = [node_id, node_id, ...]
        metadata: Dict with vehicle plates, coordinates, demands, and any
                  'unmatched' rows (only present when orders_df is given)
    """

    if not all(col in df.columns for col in ['id', 'Plaka', 'sıra', 'enlem', 'boylam', 'desi']):
        raise ValueError("Missing required columns: id, Plaka, sıra, enlem, boylam, desi")

    # 'sıra' may arrive as text (e.g. from CSV uploads); sorting it as a string
    # would order "10" before "2" and scramble the route sequence.
    df = df.copy()
    df['sıra'] = pd.to_numeric(df['sıra'], errors='coerce')

    coord_index = None
    unmatched_rows = []
    if orders_df is not None and not orders_df.empty:
        # Try tight precision first, fall back to a looser match for rows
        # that don't hit (rounding/precision drift between exports).
        coord_index_tight = _build_coord_index(orders_df, decimals=6)
        coord_index_loose = _build_coord_index(orders_df, decimals=4)

        def match_node_id(lat: float, lon: float):
            key6 = (round(float(lat), 6), round(float(lon), 6))
            if key6 in coord_index_tight:
                return coord_index_tight[key6]
            key4 = (round(float(lat), 4), round(float(lon), 4))
            return coord_index_loose.get(key4)

        df['_matched_node_id'] = [
            match_node_id(row['enlem'], row['boylam']) for _, row in df.iterrows()
        ]
        unmatched_rows = df.loc[df['_matched_node_id'].isna(), 'id'].tolist()
        df = df.loc[df['_matched_node_id'].notna()].copy()
        df['_matched_node_id'] = df['_matched_node_id'].astype(int)
        id_column = '_matched_node_id'
    else:
        id_column = 'id'

    # Group by vehicle plate
    vehicles = df['Plaka'].unique()
    routes = []
    metadata = {
        'vehicles': [],
        'coords': {},  # node_id -> (lat, lon)
        'demands': {},  # node_id -> desi
        'products': {},  # node_id -> ürün
        'plates': {},  # node_id -> Plaka
        'unmatched': unmatched_rows,
    }

    for plate in vehicles:
        vehicle_orders = df[df['Plaka'] == plate].sort_values('sıra')
        route = vehicle_orders[id_column].tolist()
        routes.append(route)
        metadata['vehicles'].append(plate)

        # Store coordinates and demands
        for _, row in vehicle_orders.iterrows():
            # .iterrows() upcasts a mixed int/float row to float64, so cast
            # back to int explicitly or these keys won't match an int id.
            node_id = int(row[id_column])
            metadata['coords'][node_id] = (float(row['enlem']), float(row['boylam']))
            metadata['demands'][node_id] = float(row['desi'])
            metadata['products'][node_id] = row.get('ürün', 'N/A')
            metadata['plates'][node_id] = plate

    return routes, metadata


def calculate_route_metrics(route: List[int], D: np.ndarray, T: np.ndarray,
                            demand: np.ndarray, service_time: np.ndarray,
                            depot: int = 0) -> Dict[str, float]:
    """Calculate distance, time, load, and energy for a route."""

    if not route:
        return {
            "distance_km": 0.0,
            "time_min": 0.0,
            "load_desi": 0.0,
            "energy_kwh": 0.0,
            "num_stops": 0,
        }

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
        "num_stops": len(route),
    }


def analyze_solution(routes: List[List[int]], D: np.ndarray, T: np.ndarray,
                     demand: np.ndarray, service_time: np.ndarray,
                     battery_capacity: float, vehicle_capacity: float,
                     max_shift_duration: float = 540, depot: int = 0) -> Dict[str, Any]:
    """
    Analyze external solution for feasibility and metrics.
    """

    results = {
        "total_vehicles": len(routes),
        "total_distance_km": 0.0,
        "total_time_min": 0.0,
        "total_load_desi": 0.0,
        "total_energy_kwh": 0.0,
        "routes": [],
        "violations": [],
    }

    for v_idx, route in enumerate(routes):
        if not route:
            continue

        metrics = calculate_route_metrics(route, D, T, demand, service_time, depot)
        metrics['vehicle_id'] = v_idx
        metrics['route'] = route

        # Check feasibility
        violations = []

        if metrics['time_min'] > max_shift_duration:
            violations.append({
                'type': 'time',
                'value': metrics['time_min'],
                'limit': max_shift_duration,
                'excess': metrics['time_min'] - max_shift_duration,
            })

        if metrics['load_desi'] > vehicle_capacity:
            violations.append({
                'type': 'capacity',
                'value': metrics['load_desi'],
                'limit': vehicle_capacity,
                'excess': metrics['load_desi'] - vehicle_capacity,
            })

        if metrics['energy_kwh'] > battery_capacity:
            violations.append({
                'type': 'energy',
                'value': metrics['energy_kwh'],
                'limit': battery_capacity,
                'excess': metrics['energy_kwh'] - battery_capacity,
            })

        metrics['violations'] = violations
        results['routes'].append(metrics)

        results['total_distance_km'] += metrics['distance_km']
        results['total_time_min'] += metrics['time_min']
        results['total_load_desi'] += metrics['load_desi']
        results['total_energy_kwh'] += metrics['energy_kwh']

        if violations:
            results['violations'].extend([
                {'vehicle': v_idx, **v} for v in violations
            ])

    return results


def format_analysis_report(analysis: Dict[str, Any]) -> str:
    """Format analysis results as readable report."""

    lines = []
    lines.append("=" * 60)
    lines.append("EXTERNAL SOLUTION ANALYSIS")
    lines.append("=" * 60)
    lines.append("")

    lines.append(f"📊 SUMMARY")
    lines.append(f"  Vehicles: {analysis['total_vehicles']}")
    lines.append(f"  Total Distance: {analysis['total_distance_km']:.1f} km")
    lines.append(f"  Total Time: {analysis['total_time_min']:.0f} min ({analysis['total_time_min']/60:.1f}h)")
    lines.append(f"  Total Load: {analysis['total_load_desi']:.0f} desi")
    lines.append(f"  Total Energy: {analysis['total_energy_kwh']:.1f} kWh")
    lines.append("")

    lines.append("🚚 PER-VEHICLE METRICS")
    lines.append("-" * 60)

    for r in analysis['routes']:
        status = "✅" if not r['violations'] else "❌"
        lines.append(f"{status} Vehicle {r['vehicle_id']}: {r['num_stops']} stops")
        lines.append(f"   Distance: {r['distance_km']:.1f} km | Time: {r['time_min']:.0f} min")
        lines.append(f"   Load: {r['load_desi']:.0f} desi | Energy: {r['energy_kwh']:.1f} kWh")

        if r['violations']:
            for v in r['violations']:
                lines.append(f"   ⚠️  {v['type'].upper()}: {v['value']:.1f} > {v['limit']:.1f} (excess: {v['excess']:.1f})")

        lines.append("")

    if analysis['violations']:
        lines.append(f"⚠️  FEASIBILITY VIOLATIONS: {len(analysis['violations'])}")
        lines.append("-" * 60)
        for v in analysis['violations']:
            lines.append(f"  Vehicle {v['vehicle']}: {v['type']} violation")
    else:
        lines.append("✅ NO FEASIBILITY VIOLATIONS")

    lines.append("=" * 60)

    return "\n".join(lines)
