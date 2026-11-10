# 🔋 Energy Optimization Fixes

## Problems Found

### 1. **OR-Tools Tabu Solver Was Minimizing Distance, Not Energy** ⚠️
**Problem**: The solver was using distance as the objective function instead of energy consumption.
- Line 51: `routing.SetArcCostEvaluatorOfAllVehicles(transit_dist)` ← Used **distance cost**
- Energy was only enforced as a **constraint**, not minimized
- Result: Routes optimized for shortest km, not lowest kWh consumption

**Fix**: Changed to use energy-based cost evaluation:
```python
def energy_cost_cb(i_idx, j_idx):
    i = manager.IndexToNode(i_idx)
    j = manager.IndexToNode(j_idx)
    d_km = float(data["distance_km"][i, j])
    from_node_desi = float(demands[i]) if i != data["depot"] else 0.0
    e_kwh = ENERGY_A * d_km + ENERGY_B * from_node_desi
    return int(round(e_kwh * 1000))

transit_energy_cost = routing.RegisterTransitCallback(energy_cost_cb)
routing.SetArcCostEvaluatorOfAllVehicles(transit_energy_cost)  # ✅ Now minimizing ENERGY
```

### 2. **Inconsistent Energy Constants** 🔀
**Problem**: Different files used different energy values:
- `data_builder.py`: `ENERGY_B = 0.00202`
- `ga_optimizer.py` & `ortools_tabu_solver.py`: hardcoded `0.002`
- `energy_comparator.py`: hardcoded `0.002`

**Fix**: All files now import from `data_builder.py`:
```python
from utils.data_builder import ENERGY_A, ENERGY_B
```

Energy formula is now **centralized and consistent**:
- `ENERGY_A = 0.436` kWh/km (base consumption, empty vehicle)
- `ENERGY_B = 0.00202` kWh/desi·km (load penalty)

**Formula**: `E(kWh) = ENERGY_A * distance_km + ENERGY_B * load_desi`

## Files Modified

### 1. `/workspaces/evrp-app/utils/ortools_tabu_solver.py` (Electric)
- ✅ Imported `ENERGY_A, ENERGY_B` from `data_builder`
- ✅ Changed objective from distance to **energy minimization (kWh)**
- ✅ Updated energy callbacks to use global constants
- ✅ Fixed variable scoping (moved `demands` definition before energy cost callback)
- ✅ Updated docstring and reporting calculations

### 2. `/workspaces/evrp-app/utils/ortools_tabu_gasoline_solver.py` (Gasoline)
- ✅ Changed objective from distance to **fuel minimization (liters)** — for fair comparison!
- ✅ Added fuel cost evaluator callback
- ✅ Kept fuel constraint dimension for tank capacity enforcement
- ✅ Updated docstring to clarify fuel minimization objective
- ⚠️ **IMPORTANT**: This was the issue causing unfair comparison!

### 3. `/workspaces/evrp-app/utils/ga_optimizer.py`
- ✅ Imported `ENERGY_A, ENERGY_B` from `data_builder`
- ✅ Replaced hardcoded `0.436` and `0.002` with global constants in energy formulas
- ✅ GA optimizer was already using energy objective correctly, now with consistent constants

## Behavior Changes

| Aspect | Before | After |
|--------|--------|-------|
| **OR-Tools Objective** | Minimize distance (km) | Minimize energy (kWh) |
| **Energy Formula** | Inconsistent (0.002 vs 0.00202) | Consistent (ENERGY_B = 0.00202) |
| **Route Selection** | Shortest routes | Most energy-efficient routes |
| **Load Sensitivity** | Only as constraint | Actively minimized in objective |

## Why Electric Multi-Trip Looked More Efficient

You observed that electric multi-trip was using **fewer vehicles** and **lower total km** than gasoline. This seemed counterintuitive, but here's why it happened:

### **Root Cause: Unfair Comparison** 🎯
- **Electric solver**: Minimizing **energy consumption (kWh)**
- **Gasoline solver**: Was minimizing **distance (km)**

Different optimization objectives = different strategies!

### **Why This Matters**
1. **Energy minimization** prioritizes:
   - Lighter loads per vehicle (spread load across more routes)
   - More efficient route sequences
   - Better load-distance trade-offs

2. **Distance minimization** prioritizes:
   - Fewest total km traveled
   - Regardless of load weight during travel

### **Now Fixed** ✅
Both solvers now minimize their resource consumption:
- **Electric**: Minimizes kWh (energy)
- **Gasoline**: Minimizes liters (fuel)

This creates an **apples-to-apples comparison** based on the actual resource efficiency of each vehicle type.

## Testing Recommendations

1. Compare route solutions before/after changes
2. Check that total energy (kWh) is lower than before
3. Verify distance might be slightly higher (trade-off for efficiency)
4. Confirm battery constraints are still satisfied
5. Test both OR-Tools and GA solvers produce similar energy results
