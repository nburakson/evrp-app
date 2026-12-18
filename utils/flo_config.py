# utils/flo_config.py
"""Configuration constants for the Flo Günlük Planlama page.

Kept separate from the main EVRP app's globals so this feature stays fully
isolated from App.py and the existing EVRP code.
"""

# ---------------------------------------------------------------------------
# FSM (2. Boğaz Köprüsü) bridge ends — the ONLY allowed Anadolu <-> Avrupa
# crossing point used by the Flo routing matrices.
# ---------------------------------------------------------------------------
FSM_EUROPE = (41.092100, 29.052900)   # European end of FSM ("start")
FSM_ASIA = (41.090600, 29.070400)     # Asian end of FSM ("finish")

# ---------------------------------------------------------------------------
# Depot (Anadolu side)
# ---------------------------------------------------------------------------
DEPOT_LAT = 40.87546302986312
DEPOT_LON = 29.337454151088835
DEPOT_SIDE = "Anadolu"

# ---------------------------------------------------------------------------
# Fleet / shift defaults (used when Sheet 2 of the uploaded Excel doesn't
# contain an explicit region/vehicle count breakdown)
# ---------------------------------------------------------------------------
CAPACITY_DESI = 4500
SHIFT_START_MIN = 4 * 60    # 04:00
SHIFT_END_MIN = 18 * 60     # 18:00
TRAFFIC_HOURS = range(4, 19)  # hours looked up in the traffic table (04-18)

FLEET_ANADOLU_DEFAULT = 100
FLEET_AVRUPA_DEFAULT = 151

# ---------------------------------------------------------------------------
# Order processing
# ---------------------------------------------------------------------------
SPLIT_DESI_THRESHOLD = 4500   # orders above this are split into <= this many desi
RELOAD_MINUTES_DEFAULT = 30   # time spent at depot to unload/reload for a new trip

# ---------------------------------------------------------------------------
# Solver objective weights: minimize vehicle count first, then km.
# ---------------------------------------------------------------------------
VEHICLE_FIXED_COST = 1_000_000.0
DROP_PENALTY = 5_000_000.0    # per dropped order — bigger than an extra vehicle

# ---------------------------------------------------------------------------
# Caching / OSRM
# ---------------------------------------------------------------------------
CACHE_DIR = "flo_cache"
OSRM_HOST = "https://router.project-osrm.org"
OSRM_PROFILE = "driving"
OSRM_TABLE_CHUNK = 80
OSRM_TABLE_MAX_RETRIES = 3

# ---------------------------------------------------------------------------
# Simple Bosphorus-strait polyline (north -> south, descending latitude) used
# only to classify a point as "Anadolu" (east shore) or "Avrupa" (west shore).
# Not meant to be geographically exact — just a simple, consistent divider.
# ---------------------------------------------------------------------------
BOSPHORUS_LINE = [
    (41.2400, 29.1500),
    (41.1900, 29.0900),
    (41.1500, 29.0600),
    (41.0910, 29.0610),
    (41.0550, 29.0150),
    (41.0230, 28.9950),
    (41.0000, 28.9780),
]
