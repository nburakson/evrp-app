# utils/flo_planner.py
"""Data loading, matrix building, solving and reporting for the
"Flo Günlük Planlama" page.

Self-contained (no Streamlit imports, does not import App.py) so it can be
reused/tested independently. Node numbering convention used throughout a
region sub-problem: node 0 = depot, node 1..n = orders (1-based, matching the
row order of that region's `orders` DataFrame).
"""

import datetime as dt
import hashlib
import io
import json
import math
import os
import pickle
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests

from utils import flo_config as cfg
from utils.flo_tabu import FloTabuParams, run_flo_tabu_search
from utils.traffic_time_matrices import build_time_matrices_with_traffic_optimized

TRAFFIC_CSV_PATH = os.path.join("Data", "traffic_density_2024_clean_with_dayofweek.csv")


# =============================================================================
# 1) EXCEL LOADING & CLEANING
# =============================================================================

def _normalize_tr(value) -> str:
    s = str(value) if not isinstance(value, str) else value
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return (
        s.lower()
        .replace("ı", "i").replace("ş", "s").replace("ğ", "g")
        .replace("ç", "c").replace("ö", "o").replace("ü", "u")
    )


def _clean_key(col) -> str:
    """Normalize a column name for matching: strip newlines/spaces/Turkish chars."""
    key = _normalize_tr(col)
    key = key.replace("\n", "").replace("\r", "")
    return re.sub(r"\s+", "", key)


ORDER_COLUMN_ALIASES = {
    "sipno": "SipNo",
    "siparisno": "SipNo",
    "magazakod": "MagazaKod",
    "magazakodu": "MagazaKod",
    "musterikod": "MagazaKod",
    "musterikodu": "MagazaKod",
    "magazaadi": "MagazaAdi",
    "magazaismi": "MagazaAdi",
    "musteriadi": "MagazaAdi",
    "tarih": "Tarih",
    "enlem": "Enlem",
    "lat": "Enlem",
    "latitude": "Enlem",
    "boylam": "Boylam",
    "lon": "Boylam",
    "lng": "Boylam",
    "longitude": "Boylam",
    "teslimatbaslangic": "TeslimatBaslangic",
    "teslimatbaslangicsaati": "TeslimatBaslangic",
    "teslimatbitis": "TeslimatBitis",
    "teslimatbitissaati": "TeslimatBitis",
    "teslimsuresabit": "TeslimSureSabit",
    "teslimsuresisabit": "TeslimSureSabit",
    "teslimsureilave": "TeslimSureIlave",
    "teslimsuresiilave": "TeslimSureIlave",
    "sevkdesi": "SevkDesi",
    "desi": "SevkDesi",
}

ORDER_REQUIRED_COLUMNS = list(dict.fromkeys(ORDER_COLUMN_ALIASES.values()))


def _rename_columns(df: pd.DataFrame, alias_map: dict) -> pd.DataFrame:
    rename = {}
    for col in df.columns:
        key = _clean_key(col)
        if key in alias_map:
            rename[col] = alias_map[key]
    return df.rename(columns=rename)


def _time_to_minutes(value) -> float:
    """Convert an Excel time-like cell to minutes (supports time/datetime/
    timedelta/string 'HH:MM[:SS]'/plain numbers).

    Excel stores a "time" cell as a fraction of a day (0.1875 == 04:30)
    whenever the file's number format wasn't recognized as a time type by
    openpyxl, in which case pandas hands us a plain float instead of a
    datetime.time. Treating that float as if it were already "minutes"
    (the old behaviour) silently collapses every order's window to ~0,
    which made almost everything look infeasible. Detect that case here.
    """
    if value is None:
        return 0.0
    if isinstance(value, (int, float, np.integer, np.floating)):
        if pd.isna(value):
            return 0.0
        v = float(value)
        if 0 <= v < 1:
            return v * 1440.0  # day-fraction (e.g. 0.1875 -> 04:30)
        if v >= 1:
            frac = v - math.floor(v)
            if frac > 1e-9:
                # Excel serial datetime (days since 1899-12-30 + time fraction)
                return frac * 1440.0
        return v  # already plain minutes
    if isinstance(value, dt.timedelta):
        return value.total_seconds() / 60.0
    if isinstance(value, dt.time):
        return value.hour * 60 + value.minute + value.second / 60.0
    if isinstance(value, (dt.datetime, pd.Timestamp)):
        return value.hour * 60 + value.minute + value.second / 60.0
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return 0.0
        parts = value.split(":")
        try:
            if len(parts) >= 2:
                h, m = int(parts[0]), int(parts[1])
                s = int(parts[2]) if len(parts) > 2 else 0
                return h * 60 + m + s / 60.0
            return float(value)
        except ValueError:
            return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


DEFAULT_ORDERS_HEADER_ROW = 13


def _detect_header_row(file_bytes: bytes, sheet_name, alias_map: dict,
                        max_scan_rows: int = 40, min_matches: int = 4) -> Optional[int]:
    """Scan the first `max_scan_rows` rows of a sheet (no header assumed) and
    return the row index that matches the most known column-name aliases —
    used as a fallback when the hardcoded header row guess is wrong for a
    given export of the Excel template."""
    try:
        raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name, header=None, nrows=max_scan_rows)
    except Exception:
        return None

    best_row, best_score = None, 0
    for i in range(len(raw)):
        score = sum(1 for v in raw.iloc[i].tolist() if _clean_key(v) in alias_map)
        if score > best_score:
            best_score, best_row = score, i
    return best_row if best_score >= min_matches else None


def load_orders_excel(file_bytes: bytes) -> pd.DataFrame:
    """Load & clean Sheet 1 (orders) of the Flo Excel. Tries the expected
    header row first; if that row doesn't exist or doesn't contain the
    expected columns (e.g. a slightly different export with a shifted header
    row), auto-detects the real header row before giving up."""
    header_row = DEFAULT_ORDERS_HEADER_ROW
    try:
        raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=0, header=header_row)
        df = _rename_columns(raw, ORDER_COLUMN_ALIASES)
        missing = [c for c in ORDER_REQUIRED_COLUMNS if c not in df.columns]
    except Exception:
        raw, df, missing = None, None, ORDER_REQUIRED_COLUMNS

    if missing:
        detected_row = _detect_header_row(file_bytes, 0, ORDER_COLUMN_ALIASES)
        if detected_row is not None and detected_row != header_row:
            header_row = detected_row
            raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=0, header=header_row)
            df = _rename_columns(raw, ORDER_COLUMN_ALIASES)
            missing = [c for c in ORDER_REQUIRED_COLUMNS if c not in df.columns]

    if missing:
        found_cols = ", ".join(str(c) for c in raw.columns) if raw is not None else "(sayfa okunamadı)"
        raise ValueError(
            f"Excel Sayfa1'de eksik kolon(lar): {', '.join(missing)}. "
            f"{header_row + 1}. satır başlık olarak okundu ve şu kolonlar bulundu: {found_cols}. "
            "Lütfen Sayfa1'in başlık satırının doğru yerde olduğundan ve kolon adlarının "
            "(SipNo, Mağaza kod, Mağaza Adı, Tarih, Enlem, Boylam, Teslimat Başlangıç, "
            "Teslimat Bitiş, Teslim Süre Sabit, Teslim Süre İlave, Sevk Desi) eşleştiğinden emin olun."
        )

    df = df.dropna(subset=["SipNo", "MagazaKod", "Enlem", "Boylam", "Tarih"]).copy()

    df["Enlem"] = pd.to_numeric(df["Enlem"], errors="coerce")
    df["Boylam"] = pd.to_numeric(df["Boylam"], errors="coerce")
    df["SevkDesi"] = pd.to_numeric(df["SevkDesi"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["Enlem", "Boylam"])

    df["Tarih"] = pd.to_datetime(df["Tarih"], errors="coerce").dt.date
    df = df.dropna(subset=["Tarih"])

    for col in ["TeslimatBaslangic", "TeslimatBitis", "TeslimSureSabit", "TeslimSureIlave"]:
        df[col] = df[col].apply(_time_to_minutes)

    sip_str = df["SipNo"].astype(str).str.strip()
    suffix = sip_str.str.lower().str[-1]
    df["SiparisTipi"] = np.where(
        suffix == "p", "Palet", np.where(suffix == "k", "Koli", "Bilinmiyor")
    )
    df["SipNo"] = sip_str
    df["MagazaKod"] = df["MagazaKod"].astype(str).str.strip()
    df["MagazaAdi"] = df["MagazaAdi"].astype(str).str.strip()

    return df.reset_index(drop=True)


REGION_ALIASES = {"anadolu": "Anadolu", "avrupa": "Avrupa"}


def load_vehicles_excel(file_bytes: bytes) -> dict:
    """Load Sheet 2 (vehicles, header=9). Falls back to config defaults when
    a region/count breakdown can't be found."""
    result = {
        "Anadolu": {
            "count": cfg.FLEET_ANADOLU_DEFAULT, "capacity_desi": cfg.CAPACITY_DESI,
            "shift_start_min": cfg.SHIFT_START_MIN, "shift_end_min": cfg.SHIFT_END_MIN,
        },
        "Avrupa": {
            "count": cfg.FLEET_AVRUPA_DEFAULT, "capacity_desi": cfg.CAPACITY_DESI,
            "shift_start_min": cfg.SHIFT_START_MIN, "shift_end_min": cfg.SHIFT_END_MIN,
        },
    }
    try:
        raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=1, header=9)
    except Exception:
        return result

    region_col = next((c for c in raw.columns if _clean_key(c) in ("bolge", "region")), None)
    if region_col is None:
        return result

    norm = raw[region_col].astype(str).map(_normalize_tr).str.strip()
    for key, canon in REGION_ALIASES.items():
        count = int((norm == key).sum())
        if count > 0:
            result[canon]["count"] = count

    return result


def load_traffic_data(path: str = TRAFFIC_CSV_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


# =============================================================================
# 2) MERGE SAME-STORE/SAME-DATE ROWS, SPLIT OVERWEIGHT STOPS
# =============================================================================

def bosphorus_side(lat: float, lon: float) -> str:
    """Classify a point as 'Anadolu' or 'Avrupa' via a simple Bosphorus
    polyline check (piecewise-linear longitude-at-latitude interpolation)."""
    pts = cfg.BOSPHORUS_LINE  # sorted north -> south (descending latitude)
    if lat >= pts[0][0]:
        p1, p2 = pts[0], pts[1]
    elif lat <= pts[-1][0]:
        p1, p2 = pts[-2], pts[-1]
    else:
        p1, p2 = pts[0], pts[1]
        for i in range(len(pts) - 1):
            if pts[i][0] >= lat >= pts[i + 1][0]:
                p1, p2 = pts[i], pts[i + 1]
                break

    lat1, lon1 = p1
    lat2, lon2 = p2
    line_lon = lon1 if lat1 == lat2 else lon1 + (lat - lat1) / (lat2 - lat1) * (lon2 - lon1)
    return "Anadolu" if lon > line_lon else "Avrupa"


def merge_and_split_orders(df: pd.DataFrame, capacity_desi: float = cfg.SPLIT_DESI_THRESHOLD) -> pd.DataFrame:
    """Merge same-store/same-date rows into one stop (summed desi, service =
    Teslim Süre Sabit once + sum of Teslim Süre İlave), then split any
    resulting stop above `capacity_desi` into same-store/same-window chunks."""
    merged_rows = []
    for (magaza_kod, tarih), g in df.groupby(["MagazaKod", "Tarih"], sort=False):
        g = g.sort_values("TeslimatBaslangic")
        total_desi = float(g["SevkDesi"].sum())
        service_min = float(g["TeslimSureSabit"].iloc[0]) + float(g["TeslimSureIlave"].sum())

        win_start = float(g["TeslimatBaslangic"].max())
        win_end = float(g["TeslimatBitis"].min())
        if win_end < win_start:
            # inconsistent windows across merged rows -> fall back to the union
            win_start = float(g["TeslimatBaslangic"].min())
            win_end = float(g["TeslimatBitis"].max())

        merged_rows.append({
            "SipNoList": ";".join(g["SipNo"].tolist()),
            "MagazaKod": magaza_kod,
            "MagazaAdi": g["MagazaAdi"].iloc[0],
            "Tarih": tarih,
            "Enlem": float(g["Enlem"].iloc[0]),
            "Boylam": float(g["Boylam"].iloc[0]),
            "WindowStartMin": win_start,
            "WindowEndMin": win_end,
            "ServiceMin": service_min,
            "Desi": total_desi,
            "SiparisSayisi": len(g),
        })
    merged = pd.DataFrame(merged_rows)

    split_rows = []
    for _, row in merged.iterrows():
        desi = row["Desi"]
        if desi <= capacity_desi or desi <= 0:
            split_rows.append({**row.to_dict(), "ChunkNo": 1, "ChunkSayisi": 1})
            continue

        n_chunks = int(math.ceil(desi / capacity_desi))
        chunk_desi = desi / n_chunks
        for c in range(n_chunks):
            split_rows.append({
                **row.to_dict(),
                "Desi": chunk_desi,
                "ServiceMin": row["ServiceMin"] * (chunk_desi / desi),
                "ChunkNo": c + 1,
                "ChunkSayisi": n_chunks,
            })

    out = pd.DataFrame(split_rows)
    out["OrderID"] = range(1, len(out) + 1)
    out["Side"] = out.apply(lambda r: bosphorus_side(r["Enlem"], r["Boylam"]), axis=1)
    return out.reset_index(drop=True)


# =============================================================================
# 3) MASTER MATRIX: depot + unique stores + FSM bridge, built once & cached
# =============================================================================

def _point_key(lat, lon):
    return (round(float(lat), 6), round(float(lon), 6))


def _osrm_table_request(host, lons, lats, src_indices, dst_indices, max_retries):
    coords = ";".join(f"{lons[i]:.6f},{lats[i]:.6f}" for i in (src_indices + dst_indices))
    src_param = ";".join(str(i) for i in range(len(src_indices)))
    dst_param = ";".join(str(i + len(src_indices)) for i in range(len(dst_indices)))
    url = (
        f"{host}/table/v1/{cfg.OSRM_PROFILE}/{coords}"
        f"?sources={src_param}&destinations={dst_param}&annotations=duration,distance"
    )

    last_err = None
    for _ in range(max_retries):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            data = r.json()
            durations = np.array(data["durations"], dtype=float)
            distances = np.array(data["distances"], dtype=float)
            return durations, distances
        except Exception as e:
            last_err = e
    raise RuntimeError(f"OSRM table isteği başarısız (host={host}): {last_err}")


def build_osrm_matrices(lats, lons, host: str = cfg.OSRM_HOST, chunk_size: int = cfg.OSRM_TABLE_CHUNK):
    """Build full OSRM distance(km)/duration(min) matrices, split into
    retried blocks of `chunk_size`."""
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    total = len(lats)
    ranges = [list(range(i, min(i + chunk_size, total))) for i in range(0, total, chunk_size)]

    full_T = np.zeros((total, total), dtype=float)
    full_D = np.zeros((total, total), dtype=float)
    for src_block in ranges:
        for dst_block in ranges:
            durations_sec, distances_m = _osrm_table_request(
                host, lons, lats, src_block, dst_block, cfg.OSRM_TABLE_MAX_RETRIES
            )
            full_T[np.ix_(src_block, dst_block)] = durations_sec
            full_D[np.ix_(src_block, dst_block)] = distances_m

    D = np.nan_to_num(full_D / 1000.0, nan=99.0, posinf=99.0, neginf=99.0)
    T = np.nan_to_num(full_T / 60.0, nan=9999.0, posinf=9999.0, neginf=9999.0)
    return D, T


def apply_fsm_bridge_constraint(D_osrm, T_osrm, sides, fsm_asia_idx, fsm_europe_idx):
    """Rebuild D/T so cross-side legs are forced through the FSM bridge:
    d(i,j) = d(i, fsm-end-on-i's-side) + d(FSM_ASIA, FSM_EUROPE) + d(fsm-end-on-j's-side, j)."""
    n = D_osrm.shape[0]
    D = D_osrm.copy()
    T = T_osrm.copy()
    bridge_d = D_osrm[fsm_asia_idx, fsm_europe_idx]
    bridge_t = T_osrm[fsm_asia_idx, fsm_europe_idx]
    fsm_for_side = {"Anadolu": fsm_asia_idx, "Avrupa": fsm_europe_idx}

    for i in range(n):
        fi = fsm_for_side[sides[i]]
        for j in range(n):
            if i == j or sides[i] == sides[j]:
                continue
            fj = fsm_for_side[sides[j]]
            D[i, j] = D_osrm[i, fi] + bridge_d + D_osrm[fj, j]
            T[i, j] = T_osrm[i, fi] + bridge_t + T_osrm[fj, j]

    return D, T


@dataclass
class MasterMatrices:
    points: list
    sides: list
    D: np.ndarray
    T: np.ndarray
    depot_idx: int
    fsm_asia_idx: int
    fsm_europe_idx: int
    key_to_idx: dict


def build_master_matrices(all_orders: pd.DataFrame, cache_dir: str = cfg.CACHE_DIR) -> MasterMatrices:
    """Build ONE depot+stores+FSM distance/duration matrix, cached to disk and
    reused for every date (rebuilt automatically if the store set changes)."""
    os.makedirs(cache_dir, exist_ok=True)

    store_keys = sorted({_point_key(r.Enlem, r.Boylam) for r in all_orders.itertuples()})
    points = [(cfg.DEPOT_LAT, cfg.DEPOT_LON)] + store_keys + [cfg.FSM_EUROPE, cfg.FSM_ASIA]
    depot_idx = 0
    fsm_europe_idx = len(points) - 2
    fsm_asia_idx = len(points) - 1

    sig = hashlib.md5(json.dumps(points).encode()).hexdigest()
    cache_path = os.path.join(cache_dir, f"master_matrix_{sig}.pkl")
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            payload = pickle.load(f)
        return MasterMatrices(**payload)

    lats = [p[0] for p in points]
    lons = [p[1] for p in points]
    D_osrm, T_osrm = build_osrm_matrices(lats, lons)

    sides = ["Anadolu"] + [bosphorus_side(lat, lon) for lat, lon in store_keys] + ["Avrupa", "Anadolu"]
    D, T = apply_fsm_bridge_constraint(D_osrm, T_osrm, sides, fsm_asia_idx, fsm_europe_idx)
    key_to_idx = {_point_key(*p): i for i, p in enumerate(points)}

    payload = dict(
        points=points, sides=sides, D=D, T=T, depot_idx=depot_idx,
        fsm_asia_idx=fsm_asia_idx, fsm_europe_idx=fsm_europe_idx, key_to_idx=key_to_idx,
    )
    with open(cache_path, "wb") as f:
        pickle.dump(payload, f)
    return MasterMatrices(**payload)


def attach_point_index(orders: pd.DataFrame, master: MasterMatrices) -> pd.DataFrame:
    orders = orders.copy()
    orders["PointIdx"] = [
        master.key_to_idx[_point_key(lat, lon)]
        for lat, lon in zip(orders["Enlem"], orders["Boylam"])
    ]
    return orders


@dataclass
class _GeoNode:
    enlem: float
    boylam: float


def build_traffic_hourly_matrices(master: MasterMatrices, weekday: int, traffic_df: pd.DataFrame,
                                   cache_dir: str = cfg.CACHE_DIR) -> Dict[int, np.ndarray]:
    """Hourly (04:00-18:00) traffic-adjusted time matrices for one weekday,
    cached & reused across every date sharing that weekday."""
    os.makedirs(cache_dir, exist_ok=True)
    depot = _GeoNode(*master.points[master.depot_idx])
    customers = [_GeoNode(lat, lon) for lat, lon in master.points[1:]]
    cache_path = os.path.join(cache_dir, f"traffic_wd{weekday}_n{len(master.points)}.pkl")
    return build_time_matrices_with_traffic_optimized(
        D=master.D, depot=depot, customers=customers, traffic=traffic_df,
        weekday=weekday, hours=cfg.TRAFFIC_HOURS, cache_path=cache_path,
    )


# =============================================================================
# 4) PER-DATE / PER-REGION SUB-PROBLEM
# =============================================================================

@dataclass
class RegionProblem:
    date: object
    region: str
    orders: pd.DataFrame
    D: np.ndarray
    T: np.ndarray
    T_by_hour: Dict[int, np.ndarray]
    capacity_desi: float
    shift_start_min: float
    shift_end_min: float
    fleet_size: int
    reload_minutes: float
    sides: list


def build_region_problem(date, region: str, orders_date: pd.DataFrame, master: MasterMatrices,
                          T_by_hour_master: Dict[int, np.ndarray], vehicles_cfg: dict,
                          reload_minutes: float) -> tuple:
    """Returns (RegionProblem_or_None, out_of_shift_orders_df). Orders whose
    time window has NO overlap at all with the region's shift are filtered
    out here (instead of being silently clamped into a bogus zero-width
    window later), and reported separately as structurally unservable."""
    region_orders = orders_date[orders_date["Side"] == region].reset_index(drop=True)
    if region_orders.empty:
        return None, region_orders.iloc[0:0]

    veh = vehicles_cfg[region]
    shift_start_min = float(veh["shift_start_min"])
    shift_end_min = float(veh["shift_end_min"])

    outside_mask = (region_orders["WindowEndMin"] < shift_start_min) | (region_orders["WindowStartMin"] > shift_end_min)
    out_of_shift = region_orders[outside_mask].copy()
    region_orders = region_orders[~outside_mask].reset_index(drop=True)
    if region_orders.empty:
        return None, out_of_shift

    point_indices = region_orders["PointIdx"].tolist()
    all_idx = [master.depot_idx] + point_indices
    D = master.D[np.ix_(all_idx, all_idx)]
    T_by_hour = {h: m[np.ix_(all_idx, all_idx)] for h, m in T_by_hour_master.items()}
    T_static = T_by_hour[min(T_by_hour.keys())]
    sides = [master.sides[i] for i in all_idx]

    problem = RegionProblem(
        date=date, region=region, orders=region_orders, D=D, T=T_static, T_by_hour=T_by_hour,
        capacity_desi=float(veh["capacity_desi"]), shift_start_min=shift_start_min,
        shift_end_min=shift_end_min, fleet_size=int(veh["count"]),
        reload_minutes=float(reload_minutes), sides=sides,
    )
    return problem, out_of_shift


# =============================================================================
# 5) RE-TIMING / SIMULATION (shared by all solvers, after they produce stop
#    sequences, since OR-Tools/PyVRP only use a static baseline matrix)
# =============================================================================

def _resolve_hour_matrix(T_by_hour: Dict[int, np.ndarray], minute_of_day: float) -> np.ndarray:
    hour = int(minute_of_day // 60)
    keys = sorted(T_by_hour.keys())
    nearest = min(keys, key=lambda h: abs(h - hour))
    return T_by_hour[nearest]


def simulate_trip(trip_nodes: List[int], depart_time: float, problem: RegionProblem) -> dict:
    t = depart_time
    prev = 0
    load = 0.0
    km = 0.0
    stops = []
    for node in trip_nodes:
        Tm = _resolve_hour_matrix(problem.T_by_hour, t)
        travel = float(Tm[prev, node])
        leg_km = float(problem.D[prev, node])
        arr = t + travel
        row = problem.orders.iloc[node - 1]
        wstart, wend = float(row["WindowStartMin"]), float(row["WindowEndMin"])
        wait = max(0.0, wstart - arr)
        actual_arr = arr + wait
        late = max(0.0, actual_arr - wend)
        service_min = float(row["ServiceMin"])  # Teslim Süre Sabit (once) + sum(Teslim Süre İlave)
        dep = actual_arr + service_min
        load += float(row["Desi"])
        km += leg_km
        stops.append(dict(
            node=node, order_id=int(row["OrderID"]), magaza=row["MagazaAdi"],
            lat=float(row["Enlem"]), lon=float(row["Boylam"]), side=problem.sides[node],
            window_start_min=wstart, window_end_min=wend,
            travel_min=travel, leg_km=leg_km,
            arrival_min=actual_arr, wait_min=wait, departure_min=dep, service_min=service_min,
            late_min=late, missed_window=late > 1e-6, load_after=load, desi=float(row["Desi"]),
        ))
        prev = node
        t = dep

    Tm = _resolve_hour_matrix(problem.T_by_hour, t)
    travel = float(Tm[prev, 0])
    leg_km = float(problem.D[prev, 0])
    km += leg_km
    end_time = t + travel
    return dict(
        stops=stops, start_time=depart_time, end_time=end_time, total_km=km,
        total_load=load, late_minutes_total=sum(s["late_min"] for s in stops),
        return_travel_min=travel, return_leg_km=leg_km,
    )


def simulate_vehicle_trips(trips: List[List[int]], problem: RegionProblem, reload_minutes: float) -> List[dict]:
    t = problem.shift_start_min
    results = []
    for trip_nodes in trips:
        if not trip_nodes:
            continue
        res = simulate_trip(trip_nodes, t, problem)
        res["trip_no"] = len(results) + 1
        results.append(res)
        t = res["end_time"] + reload_minutes
    return results


def count_fsm_crossings(trips: List[List[int]], problem: RegionProblem):
    """Returns (fsm_crossings, mixed_region_trip). `mixed_region_trip` should
    always be False since Anadolu/Avrupa are solved as separate sub-problems;
    it's kept as a sanity check ("Avrasya geçiş")."""
    crossings = 0
    mixed = False
    for trip_nodes in trips:
        if not trip_nodes:
            continue
        seq = [0] + trip_nodes + [0]
        seq_sides = [problem.sides[n] for n in seq]
        for a, b in zip(seq_sides, seq_sides[1:]):
            if a != b:
                crossings += 1
        if len({problem.sides[n] for n in trip_nodes}) > 1:
            mixed = True
    return crossings, mixed


# =============================================================================
# 6) SOLVERS
# =============================================================================

def _solve_region_ortools(problem: RegionProblem, time_limit_s=60, max_trips_per_vehicle=3, seed=42) -> dict:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    n_customers = len(problem.orders)
    if n_customers == 0:
        return {"vehicles": [], "dropped": [], "warnings": []}

    total_desi = float(problem.orders["Desi"].sum())
    est_trips = max(1, math.ceil(total_desi / problem.capacity_desi))
    pool_size = int(max(0, min(problem.fleet_size * max(0, max_trips_per_vehicle - 1), est_trips + 10)))

    n_base = n_customers + 1  # depot + customers
    n_total = n_base + pool_size

    D = np.zeros((n_total, n_total))
    T = np.zeros((n_total, n_total))
    D[:n_base, :n_base] = problem.D
    T[:n_base, :n_base] = problem.T
    for r in range(pool_size):
        ridx = n_base + r
        D[ridx, :n_base] = problem.D[0, :]
        D[:n_base, ridx] = problem.D[:, 0]
        T[ridx, :n_base] = problem.T[0, :]
        T[:n_base, ridx] = problem.T[:, 0]

    demands = np.zeros(n_total, dtype=np.int64)
    service = np.zeros(n_total, dtype=float)
    window_lo = np.full(n_total, problem.shift_start_min, dtype=float)
    window_hi = np.full(n_total, problem.shift_end_min, dtype=float)

    for i in range(n_customers):
        row = problem.orders.iloc[i]
        demands[i + 1] = int(round(row["Desi"]))
        service[i + 1] = float(row["ServiceMin"])
        # Orders with no overlap with the shift were already filtered out in
        # build_region_problem, so this clip should normally be a no-op.
        window_lo[i + 1] = max(problem.shift_start_min, float(row["WindowStartMin"]))
        window_hi[i + 1] = max(window_lo[i + 1], min(problem.shift_end_min, float(row["WindowEndMin"])))

    for r in range(pool_size):
        demands[n_base + r] = -int(round(problem.capacity_desi))
        service[n_base + r] = float(problem.reload_minutes)

    num_vehicles = problem.fleet_size
    manager = pywrapcp.RoutingIndexManager(n_total, num_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    dist_m = np.round(D * 1000.0).astype(np.int64)

    def distance_cb(i_idx, j_idx):
        i, j = manager.IndexToNode(i_idx), manager.IndexToNode(j_idx)
        return int(dist_m[i, j])

    transit_dist = routing.RegisterTransitCallback(distance_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_dist)

    def time_cb(i_idx, j_idx):
        i, j = manager.IndexToNode(i_idx), manager.IndexToNode(j_idx)
        return int(round(T[i, j] + service[i]))

    transit_time = routing.RegisterTransitCallback(time_cb)
    horizon = 1440
    routing.AddDimension(transit_time, horizon, horizon, False, "Time")
    time_dim = routing.GetDimensionOrDie("Time")

    for idx in range(routing.Size()):
        node = manager.IndexToNode(idx)
        time_dim.CumulVar(idx).SetRange(int(window_lo[node]), int(window_hi[node]))
    for v in range(num_vehicles):
        time_dim.CumulVar(routing.Start(v)).SetRange(int(problem.shift_start_min), int(problem.shift_end_min))
        time_dim.CumulVar(routing.End(v)).SetRange(int(problem.shift_start_min), int(problem.shift_end_min))

    def demand_cb(i_idx):
        return int(demands[manager.IndexToNode(i_idx)])

    demand_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(
        demand_idx, int(problem.capacity_desi),  # slack allows the reload-node reset trick
        [int(problem.capacity_desi)] * num_vehicles, True, "Capacity",
    )

    for v in range(num_vehicles):
        routing.SetFixedCostOfVehicle(int(cfg.VEHICLE_FIXED_COST), v)

    for i in range(n_customers):
        routing.AddDisjunction([manager.NodeToIndex(i + 1)], int(cfg.DROP_PENALTY))
    for r in range(pool_size):
        routing.AddDisjunction([manager.NodeToIndex(n_base + r)], 0)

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

    solution = routing.SolveWithParameters(params)
    if solution is None:
        return {
            "vehicles": [], "dropped": list(problem.orders["OrderID"]),
            "warnings": ["OR-Tools zaman limiti içinde çözüm bulamadı."],
        }

    vehicles_out = []
    served = set()
    for v in range(num_vehicles):
        idx = routing.Start(v)
        if routing.IsEnd(solution.Value(routing.NextVar(idx))):
            continue
        trips = []
        current_trip = []
        idx = solution.Value(routing.NextVar(idx))
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            if node == 0 or node >= n_base:
                if current_trip:
                    trips.append(current_trip)
                    current_trip = []
            else:
                current_trip.append(node)
                served.add(node)
            idx = solution.Value(routing.NextVar(idx))
        if current_trip:
            trips.append(current_trip)
        if trips:
            vehicles_out.append(trips)

    dropped = [int(problem.orders.iloc[i]["OrderID"]) for i in range(n_customers) if (i + 1) not in served]
    return {"vehicles": vehicles_out, "dropped": dropped, "warnings": []}


def _solve_region_pyvrp(problem: RegionProblem, time_limit_s=60, max_trips_per_vehicle=3) -> dict:
    try:
        from pyvrp import Client, Depot, ProblemData, VehicleType
        from pyvrp._pyvrp import Location
        from pyvrp.solve import solve as pyvrp_solve
        from pyvrp.stop import MaxRuntime
    except ImportError:
        return {"vehicles": [], "dropped": [], "warnings": ["PyVRP kurulu değil; bu çözücü atlandı."]}

    n_customers = len(problem.orders)
    if n_customers == 0:
        return {"vehicles": [], "dropped": [], "warnings": []}

    locations = [Location(x=cfg.DEPOT_LON, y=cfg.DEPOT_LAT, name="depot")]
    for i in range(n_customers):
        row = problem.orders.iloc[i]
        locations.append(Location(x=float(row["Boylam"]), y=float(row["Enlem"]), name=str(row["OrderID"])))

    depots = [Depot(location=0, tw_early=int(problem.shift_start_min * 60),
                     tw_late=int(problem.shift_end_min * 60))]

    clients = []
    for i in range(n_customers):
        row = problem.orders.iloc[i]
        tw_early = int(max(problem.shift_start_min, row["WindowStartMin"]) * 60)
        tw_late = int(max(tw_early, min(problem.shift_end_min, row["WindowEndMin"]) * 60))
        clients.append(Client(
            location=i + 1, delivery=[int(round(row["Desi"]))],
            service_duration=int(round(row["ServiceMin"] * 60)),
            tw_early=tw_early, tw_late=tw_late,
            required=False, prize=int(cfg.DROP_PENALTY), name=str(row["OrderID"]),
        ))

    D_int = np.round(problem.D * 1000.0).astype(np.int64)
    T_int = np.round(problem.T * 60.0).astype(np.int64)

    try:
        vehicle_type = VehicleType(
            num_available=problem.fleet_size, capacity=[int(problem.capacity_desi)],
            start_depot=0, end_depot=0, fixed_cost=int(cfg.VEHICLE_FIXED_COST),
            tw_early=int(problem.shift_start_min * 60), tw_late=int(problem.shift_end_min * 60),
            reload_depots=[0], max_reloads=max(0, max_trips_per_vehicle - 1),
        )
    except TypeError:
        return {
            "vehicles": [], "dropped": [],
            "warnings": ["Kurulu PyVRP sürümü çoklu tur (reload depot) desteklemiyor; PyVRP atlandı."],
        }

    data = ProblemData(locations, clients, depots, [vehicle_type], [D_int], [T_int])

    try:
        result = pyvrp_solve(data, stop=MaxRuntime(float(time_limit_s)), seed=42, display=False)
    except Exception as e:
        return {"vehicles": [], "dropped": [], "warnings": [f"PyVRP çözüm hatası: {e}"]}

    vehicles_out = []
    served = set()
    for route in result.best.routes():
        trips = []
        current_trip = []
        for act in route:
            if act.is_client():
                # ScheduledActivity.idx is the index *within its activity type*
                # (i.e. the client index, 0-based), not the location index.
                # clients[i] was built with location=i+1, matching this +1.
                node = act.idx + 1
                current_trip.append(node)
                served.add(node)
            else:
                if current_trip:
                    trips.append(current_trip)
                    current_trip = []
        if current_trip:
            trips.append(current_trip)
        if trips:
            vehicles_out.append(trips)

    dropped = [int(problem.orders.iloc[i]["OrderID"]) for i in range(n_customers) if (i + 1) not in served]
    return {"vehicles": vehicles_out, "dropped": dropped, "warnings": []}


def _solve_region_tabu(problem: RegionProblem, tabu_params: Optional[FloTabuParams] = None) -> dict:
    n = len(problem.orders)
    window_lo = np.zeros(n + 1)
    window_hi = np.zeros(n + 1)
    service_min = np.zeros(n + 1)
    demand = np.zeros(n + 1)
    order_ids: List[Optional[int]] = [None] * (n + 1)

    for i in range(n):
        row = problem.orders.iloc[i]
        window_lo[i + 1] = row["WindowStartMin"]
        window_hi[i + 1] = row["WindowEndMin"]
        service_min[i + 1] = row["ServiceMin"]
        demand[i + 1] = row["Desi"]
        order_ids[i + 1] = int(row["OrderID"])

    return run_flo_tabu_search(
        D=problem.D, T_by_hour=problem.T_by_hour, window_lo=window_lo, window_hi=window_hi,
        service_min=service_min, demand=demand, sides=problem.sides, order_ids=order_ids,
        capacity_desi=problem.capacity_desi, shift_start_min=problem.shift_start_min,
        shift_end_min=problem.shift_end_min, fleet_size=problem.fleet_size,
        reload_minutes=problem.reload_minutes, params=tabu_params or FloTabuParams(),
    )


def solve_region(problem: RegionProblem, solver: str, time_limit_s: float = 60,
                  max_trips_per_vehicle: int = 3, tabu_params: Optional[FloTabuParams] = None,
                  seed: int = 42) -> dict:
    if solver == "ortools":
        return _solve_region_ortools(problem, time_limit_s, max_trips_per_vehicle, seed)
    if solver == "pyvrp":
        return _solve_region_pyvrp(problem, time_limit_s, max_trips_per_vehicle)
    if solver == "tabu":
        params = tabu_params or FloTabuParams(time_limit_s=time_limit_s)
        return _solve_region_tabu(problem, params)
    raise ValueError(f"Bilinmeyen solver: {solver}")


# =============================================================================
# 7) PER-DATE ORCHESTRATION (with on-disk result caching)
# =============================================================================

def _fmt_hhmm(minutes_from_midnight: float) -> str:
    minutes_from_midnight = int(round(minutes_from_midnight)) % 1440
    return f"{minutes_from_midnight // 60:02d}:{minutes_from_midnight % 60:02d}"


def solve_date(date, orders_for_date: pd.DataFrame, master: MasterMatrices, traffic_df: pd.DataFrame,
               vehicles_cfg: dict, solver: str, time_limit_s: float = 60,
               reload_minutes: float = cfg.RELOAD_MINUTES_DEFAULT, max_trips_per_vehicle: int = 3,
               tabu_params: Optional[FloTabuParams] = None, cache_dir: str = cfg.CACHE_DIR,
               force_recompute: bool = False) -> dict:
    weekday = date.weekday()
    T_by_hour = build_traffic_hourly_matrices(master, weekday, traffic_df, cache_dir)

    orders_sig_cols = orders_for_date[["OrderID", "Desi", "WindowStartMin", "WindowEndMin", "PointIdx", "Side"]]
    sig_payload = dict(
        date=str(date), solver=solver, time_limit_s=time_limit_s, reload_minutes=reload_minutes,
        max_trips_per_vehicle=max_trips_per_vehicle, vehicles_cfg=vehicles_cfg,
        orders_hash=hashlib.md5(orders_sig_cols.to_json().encode()).hexdigest(),
    )
    sig = hashlib.md5(json.dumps(sig_payload, sort_keys=True, default=str).encode()).hexdigest()
    os.makedirs(cache_dir, exist_ok=True)
    result_cache_path = os.path.join(cache_dir, f"date_result_{sig}.pkl")

    if not force_recompute and os.path.exists(result_cache_path):
        with open(result_cache_path, "rb") as f:
            return pickle.load(f)

    all_vehicles_out = []
    dropped_all = []
    warnings_all = []
    problem_by_region = {}

    for region in ["Anadolu", "Avrupa"]:
        problem, out_of_shift = build_region_problem(
            date, region, orders_for_date, master, T_by_hour, vehicles_cfg, reload_minutes,
        )
        problem_by_region[region] = problem

        for _, row in out_of_shift.iterrows():
            dropped_all.append({
                "OrderID": row["OrderID"], "MagazaAdi": row["MagazaAdi"], "Bölge": region,
                "Teslimat Başlangıç": _fmt_hhmm(row["WindowStartMin"]),
                "Teslimat Bitiş": _fmt_hhmm(row["WindowEndMin"]),
                "Sebep": "Vardiya dışı zaman penceresi (04:00-18:00 ile hiç örtüşmüyor)",
            })

        if problem is None:
            continue

        raw = solve_region(problem, solver, time_limit_s=time_limit_s,
                            max_trips_per_vehicle=max_trips_per_vehicle, tabu_params=tabu_params)
        warnings_all.extend(raw.get("warnings", []))

        dropped_rows = problem.orders[problem.orders["OrderID"].isin(raw.get("dropped", []))]
        for _, row in dropped_rows.iterrows():
            dropped_all.append({
                "OrderID": row["OrderID"], "MagazaAdi": row["MagazaAdi"], "Bölge": region,
                "Teslimat Başlangıç": _fmt_hhmm(row["WindowStartMin"]),
                "Teslimat Bitiş": _fmt_hhmm(row["WindowEndMin"]),
                "Sebep": "Çözücü zaman/kapasite/filo kısıtları içinde yerleştiremedi",
            })

        for vehicle_idx, trips in enumerate(raw.get("vehicles", [])):
            trip_results = simulate_vehicle_trips(trips, problem, reload_minutes)
            fsm_count, mixed = count_fsm_crossings(trips, problem)
            if mixed:
                # Should never happen: Anadolu/Avrupa are solved as fully
                # separate sub-problems with disjoint fleets, so a single
                # vehicle/trip can never contain stops from both sides.
                warnings_all.append(
                    f"⚠️ Bütünlük hatası: {region} aracı {vehicle_idx + 1} her iki yakadan durak içeriyor."
                )
            all_vehicles_out.append({
                "region": region, "vehicle_no": vehicle_idx + 1, "trips": trip_results,
                "fsm_crossings": fsm_count, "mixed_region_trip": mixed,
            })

    total_km = sum(sum(t["total_km"] for t in v["trips"]) for v in all_vehicles_out)
    total_fsm = sum(v["fsm_crossings"] for v in all_vehicles_out)
    avrasya_gecis = sum(1 for v in all_vehicles_out if v["mixed_region_trip"])
    used_anadolu = sum(1 for v in all_vehicles_out if v["region"] == "Anadolu")
    used_avrupa = sum(1 for v in all_vehicles_out if v["region"] == "Avrupa")
    fleet_exceeded = used_anadolu > vehicles_cfg["Anadolu"]["count"] or used_avrupa > vehicles_cfg["Avrupa"]["count"]

    summary = {
        "Tarih": date.strftime("%d.%m.%Y"),
        "Sipariş sayısı": int(len(orders_for_date)),
        "Toplam desi": round(float(orders_for_date["Desi"].sum()), 1),
        "Araç sayısı": len(all_vehicles_out),
        "Toplam km": round(total_km, 2),
        "FSM geçiş": total_fsm,
        "Avrasya geçiş": avrasya_gecis,
        "Filo aşıldı": fleet_exceeded,
        "Teslim edilemeyen sipariş": len(dropped_all),
    }

    result = {
        "date": date, "solver": solver, "vehicles": all_vehicles_out,
        "dropped_orders": dropped_all, "summary": summary, "warnings": warnings_all,
        "problem_by_region": problem_by_region,
    }

    try:
        with open(result_cache_path, "wb") as f:
            pickle.dump(result, f)
    except Exception:
        pass

    return result


# =============================================================================
# 8) REPORTING: tables & Excel export
# =============================================================================

def build_summary_dataframe(date_results: List[dict]) -> pd.DataFrame:
    return pd.DataFrame([r["summary"] for r in date_results])


def build_vehicle_table(date_result: dict) -> pd.DataFrame:
    rows = []
    for v in date_result["vehicles"]:
        for trip in v["trips"]:
            stop_names = " -> ".join(str(s["magaza"]) for s in trip["stops"])
            rows.append({
                "Bölge": v["region"], "Araç No": v["vehicle_no"], "Tur No": trip["trip_no"],
                "Durak Sayısı": len(trip["stops"]), "Duraklar": stop_names,
                "Başlangıç": _fmt_hhmm(trip["start_time"]), "Bitiş": _fmt_hhmm(trip["end_time"]),
                "Toplam Yük (desi)": round(trip["total_load"], 1),
                "Toplam km": round(trip["total_km"], 2),
                "Toplam Servis Süresi (dk)": round(sum(s["service_min"] for s in trip["stops"]), 1),
                "Toplam Bekleme (dk)": round(sum(s["wait_min"] for s in trip["stops"]), 1),
                "Geciken Durak": sum(1 for s in trip["stops"] if s["missed_window"]),
            })
    return pd.DataFrame(rows)


def build_stop_table(date_result: dict) -> pd.DataFrame:
    """Per-stop detail: Teslimat Başlangıç/Bitiş (planned window) side-by-side
    with the actual (re-timed, traffic-aware) arrival. "Servis Süresi" (Teslim
    Süre Sabit + Teslim Süre İlave) is reported separately from "Bekleme"
    (time spent waiting for the window to open) — they are not the same thing."""
    rows = []
    for v in date_result["vehicles"]:
        for trip in v["trips"]:
            for order_seq, s in enumerate(trip["stops"], start=1):
                rows.append({
                    "Bölge": v["region"], "Araç No": v["vehicle_no"], "Tur No": trip["trip_no"],
                    "Sıra": order_seq, "Mağaza": s["magaza"], "Sipariş": s["order_id"],
                    "Teslimat Başlangıç": _fmt_hhmm(s["window_start_min"]),
                    "Teslimat Bitiş": _fmt_hhmm(s["window_end_min"]),
                    "Gerçek Varış": _fmt_hhmm(s["arrival_min"]),
                    "Trafik Süresi (dk)": round(s["travel_min"], 1),
                    "Bekleme (dk)": round(s["wait_min"], 1),
                    "Servis Süresi (dk)": round(s["service_min"], 1),
                    "Gecikme (dk)": round(s["late_min"], 1),
                    "Zaman Penceresi Kaçtı": s["missed_window"],
                    "Desi": round(s["desi"], 1),
                })
    return pd.DataFrame(rows)


def export_summary_excel(summary_df: pd.DataFrame, dropped_by_date: Dict[str, list]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Özet", index=False)
        for date_str, dropped in dropped_by_date.items():
            if dropped:
                sheet_name = f"Teslim Edilemeyen {date_str}"[:31]
                pd.DataFrame(dropped).to_excel(writer, sheet_name=sheet_name, index=False)
    return buf.getvalue()


# =============================================================================
# 9) FOLIUM MAP
# =============================================================================

def _osrm_route_multi(osrm_client, latlon_waypoints):
    coords = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in latlon_waypoints)
    url = f"{osrm_client.host}/route/v1/{osrm_client.profile}/{coords}?overview=full&geometries=polyline"
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        j = r.json()
        if not j.get("routes"):
            return []
        from polyline import decode
        return [(lat, lon) for lat, lon in decode(j["routes"][0]["geometry"])]
    except Exception:
        return []


def _route_line(osrm_client, start_latlon, end_latlon):
    """OSRM route for the map; cross-side legs pass the FSM bridge as via waypoints."""
    side_start = bosphorus_side(*start_latlon)
    side_end = bosphorus_side(*end_latlon)
    if side_start == side_end:
        return osrm_client.route((start_latlon[1], start_latlon[0]), (end_latlon[1], end_latlon[0]))

    fsm_at_start = cfg.FSM_ASIA if side_start == "Anadolu" else cfg.FSM_EUROPE
    fsm_at_end = cfg.FSM_ASIA if side_end == "Anadolu" else cfg.FSM_EUROPE
    return _osrm_route_multi(osrm_client, [start_latlon, fsm_at_start, fsm_at_end, end_latlon])


def build_folium_map(date_result: dict, osrm_client):
    import folium
    import matplotlib.colors as mcolors
    from folium.plugins import BeautifyIcon, PolyLineTextPath

    from utils.map_tiles import get_carto_tile_config

    carto_tiles, carto_attr = get_carto_tile_config()
    m = folium.Map(location=[cfg.DEPOT_LAT, cfg.DEPOT_LON], zoom_start=11, tiles=carto_tiles, attr=carto_attr)

    folium.Marker(
        [cfg.DEPOT_LAT, cfg.DEPOT_LON], tooltip="🚩 <b>Depo</b>",
        icon=BeautifyIcon(icon_shape="star", border_color="red", background_color="red", text_color="white"),
    ).add_to(m)
    for name, (lat, lon) in [("FSM Avrupa Ucu", cfg.FSM_EUROPE), ("FSM Anadolu Ucu", cfg.FSM_ASIA)]:
        folium.Marker(
            [lat, lon], tooltip=f"🌉 <b>{name}</b>",
            icon=BeautifyIcon(icon_shape="marker", border_color="#555555",
                               background_color="#555555", text_color="white"),
        ).add_to(m)

    color_list = list(mcolors.TABLEAU_COLORS.values())
    all_points = [(cfg.DEPOT_LAT, cfg.DEPOT_LON)]

    for v_idx, v in enumerate(date_result["vehicles"]):
        color = color_list[v_idx % len(color_list)]
        label = f"{v['region']} Araç {v['vehicle_no']}"
        vehicle_tag = f"{v['region'][0]}{v['vehicle_no']}"  # e.g. "A12" / "V7" shown on the route itself
        prev_point = (cfg.DEPOT_LAT, cfg.DEPOT_LON)

        def _draw_segment(seg, tooltip_html):
            if not seg:
                return
            line = folium.PolyLine(seg, color=color, weight=5, opacity=0.8,
                                    tooltip=folium.Tooltip(tooltip_html))
            line.add_to(m)
            # Repeats the vehicle id as text directly along the route line.
            PolyLineTextPath(
                line, f"  {vehicle_tag}  ", repeat=True, offset=7,
                attributes={"fill": color, "font-weight": "bold", "font-size": "13"},
            ).add_to(m)

        for trip in v["trips"]:
            prev_label = "Depo"
            for stop in trip["stops"]:
                point = (stop["lat"], stop["lon"])
                seg = _route_line(osrm_client, prev_point, point)
                to_label = f"Sipariş {stop['order_id']}"
                _draw_segment(
                    seg,
                    f"<b>{label}</b> - Tur {trip['trip_no']}<br>"
                    f"{prev_label} → {to_label}<br>"
                    f"Trafik süresi: {stop['travel_min']:.1f} dk<br>"
                    f"Mesafe: {stop['leg_km']:.2f} km",
                )

                late_html = "<br><b style='color:#C1121F'>⚠️ Zaman penceresi kaçtı</b>" if stop["missed_window"] else ""
                folium.Marker(
                    point,
                    tooltip=(
                        f"<b>{stop['magaza']}</b><br>"
                        f"Sipariş: {stop['order_id']}<br>"
                        f"Araç: {label}<br>"
                        f"Teslimat Başlangıç: {_fmt_hhmm(stop['window_start_min'])}<br>"
                        f"Teslimat Bitiş: {_fmt_hhmm(stop['window_end_min'])}<br>"
                        f"Gerçek Varış: {_fmt_hhmm(stop['arrival_min'])}<br>"
                        f"Bekleme: {stop['wait_min']:.0f} dk<br>"
                        f"Servis Süresi: {stop['service_min']:.0f} dk<br>"
                        f"Desi: {stop['desi']:.0f}"
                        f"{late_html}"
                    ),
                    icon=BeautifyIcon(number=str(stop["order_id"])[-3:], background_color=color,
                                       text_color="white", border_color="black", border_width=2),
                ).add_to(m)
                all_points.append(point)
                prev_point = point
                prev_label = to_label

            seg = _route_line(osrm_client, prev_point, (cfg.DEPOT_LAT, cfg.DEPOT_LON))
            _draw_segment(
                seg,
                f"<b>{label}</b> - Tur {trip['trip_no']} dönüş<br>"
                f"{prev_label} → Depo<br>"
                f"Trafik süresi: {trip['return_travel_min']:.1f} dk<br>"
                f"Mesafe: {trip['return_leg_km']:.2f} km",
            )
            prev_point = (cfg.DEPOT_LAT, cfg.DEPOT_LON)

    if len(all_points) > 1:
        m.fit_bounds(all_points)
    return m
