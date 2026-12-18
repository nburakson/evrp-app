# pages/Flo_Gunluk_Planlama.py
"""Flo Günlük Planlama — daily store-delivery fleet routing (gasoline vehicles,
no battery/energy constraint). Fully separate from App.py / the EVRP tabs."""

import hashlib

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from utils import flo_config as cfg
from utils.flo_planner import (
    attach_point_index,
    build_folium_map,
    build_master_matrices,
    build_summary_dataframe,
    build_stop_table,
    build_vehicle_table,
    export_summary_excel,
    load_orders_excel,
    load_traffic_data,
    load_vehicles_excel,
    merge_and_split_orders,
    solve_date,
)
from utils.flo_tabu import FloTabuParams
from utils.osrm_client import OSRMClient
from utils.ui_components import apply_custom_css, info_card, render_header, warning_card

st.set_page_config(page_title="Flo Günlük Planlama", layout="wide", page_icon="📦")
apply_custom_css()
render_header(
    "Flo Günlük Planlama",
    "Mağaza teslimatları için günlük filo rotalama (benzinli araçlar, batarya kısıtı yok)",
)

SOLVER_LABELS = {"OR-Tools Tabu Search": "ortools", "Özel Tabu Search": "tabu", "PyVRP": "pyvrp"}

for key, default in [
    ("flo_data_sig", None), ("flo_orders", None), ("flo_vehicles_cfg", None),
    ("flo_master", None), ("flo_results", {}),
]:
    if key not in st.session_state:
        st.session_state[key] = default


def _render_folium_safe(map_obj, width, height):
    try:
        st_folium(map_obj, width=width, height=height, key="flo_map")
    except Exception:
        st.warning("Harita bileşeni yüklenemedi; HTML olarak gösteriliyor.")
        st.components.v1.html(map_obj._repr_html_(), width=width, height=height, scrolling=False)


# =============================================================================
# SIDEBAR: upload + solver settings
# =============================================================================
with st.sidebar:
    st.header("📁 Veri")
    uploaded = st.file_uploader("Sipariş Excel dosyası (.xlsx)", type=["xlsx", "xls"])

    st.header("⚙️ Çözücü Ayarları")
    solver_label = st.selectbox("Çözücü", list(SOLVER_LABELS.keys()))
    time_limit_s = st.number_input("Zaman limiti (sn)", min_value=5, max_value=600, value=60, step=5)
    reload_minutes = st.number_input(
        "Depoda yeniden yükleme süresi (dk)", min_value=0, max_value=120,
        value=cfg.RELOAD_MINUTES_DEFAULT, step=5,
    )
    max_trips_per_vehicle = st.number_input("Araç başına maksimum tur sayısı", min_value=1, max_value=6, value=3)

if uploaded is not None:
    file_bytes = uploaded.getvalue()
    data_sig = hashlib.md5(file_bytes).hexdigest()
    if st.session_state["flo_data_sig"] != data_sig:
        with st.spinner("Excel okunuyor, siparişler temizleniyor ve birleştiriliyor..."):
            try:
                orders_raw = load_orders_excel(file_bytes)
                orders = merge_and_split_orders(orders_raw)
                vehicles_cfg = load_vehicles_excel(file_bytes)
            except Exception as e:
                st.error(f"Excel okunamadı: {e}")
                st.stop()
        st.session_state["flo_orders"] = orders
        st.session_state["flo_vehicles_cfg"] = vehicles_cfg
        st.session_state["flo_data_sig"] = data_sig
        st.session_state["flo_master"] = None
        st.session_state["flo_results"] = {}

orders = st.session_state["flo_orders"]
vehicles_cfg = st.session_state["flo_vehicles_cfg"]

if orders is None:
    info_card("Başlamak için", "Soldan sipariş Excel dosyasını yükleyin.", icon="📦")
    st.stop()

st.success(
    f"{len(orders)} teslimat durağı • {orders['MagazaKod'].nunique()} mağaza • "
    f"{orders['Tarih'].nunique()} farklı tarih yüklendi."
)
with st.expander("🚚 Filo özeti (Sayfa 2)"):
    st.json(vehicles_cfg)

if st.session_state["flo_master"] is None:
    with st.spinner("OSRM mesafe/süre matrisi oluşturuluyor (depo + mağazalar + FSM köprüsü)... Bu işlem veri setinin boyutuna göre birkaç dakika sürebilir."):
        try:
            st.session_state["flo_master"] = build_master_matrices(orders)
        except Exception as e:
            st.error(f"Mesafe/süre matrisi oluşturulamadı: {e}")
            st.stop()

master = st.session_state["flo_master"]
if "PointIdx" not in orders.columns:
    orders = attach_point_index(orders, master)
    st.session_state["flo_orders"] = orders

traffic_df = load_traffic_data()

dates_available = sorted(orders["Tarih"].unique())
min_date, max_date = dates_available[0], dates_available[-1]
with st.sidebar:
    st.header("📅 Tarih")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        range_start = st.date_input(
            "Başlangıç tarihi", value=min_date, min_value=min_date, max_value=max_date,
        )
    with col_d2:
        range_end = st.date_input(
            "Bitiş tarihi", value=max_date, min_value=min_date, max_value=max_date,
        )
    if range_start > range_end:
        st.warning("Başlangıç tarihi bitiş tarihinden sonra olamaz; aralık ters çevrildi.")
        range_start, range_end = range_end, range_start

    dates_in_range = [d for d in dates_available if range_start <= d <= range_end]
    if not dates_in_range:
        st.warning("Seçilen tarih aralığında veri yok; tüm tarihler gösteriliyor.")
        dates_in_range = dates_available

    selected_date = st.selectbox(
        "Tarih filtresi", dates_in_range, format_func=lambda d: d.strftime("%d.%m.%Y"),
    )

solver_key = SOLVER_LABELS[solver_label]
tabu_params = FloTabuParams(time_limit_s=float(time_limit_s))

col1, col2 = st.columns(2)
with col1:
    solve_selected = st.button("▶️ Seçili tarihi çöz", use_container_width=True)
with col2:
    solve_all = st.button("⏩ Aralıktaki tarihleri çöz", use_container_width=True)

if solve_selected or solve_all:
    dates_to_solve = [selected_date] if solve_selected else dates_in_range
    progress = st.progress(0.0, text="Çözülüyor...")
    for i, d in enumerate(dates_to_solve):
        progress.progress((i) / max(1, len(dates_to_solve)), text=f"{d.strftime('%d.%m.%Y')} çözülüyor...")
        orders_for_date = orders[orders["Tarih"] == d]
        try:
            result = solve_date(
                d, orders_for_date, master, traffic_df, vehicles_cfg, solver_key,
                time_limit_s=float(time_limit_s), reload_minutes=float(reload_minutes),
                max_trips_per_vehicle=int(max_trips_per_vehicle), tabu_params=tabu_params,
            )
            st.session_state["flo_results"][str(d)] = result
        except Exception as e:
            st.session_state["flo_results"][str(d)] = {
                "date": d, "solver": solver_key, "vehicles": [], "dropped_orders": [],
                "summary": {
                    "Tarih": d.strftime("%d.%m.%Y"), "Sipariş sayısı": int(len(orders_for_date)),
                    "Toplam desi": round(float(orders_for_date["Desi"].sum()), 1),
                    "Araç sayısı": 0, "Toplam km": 0.0, "FSM geçiş": 0, "Avrasya geçiş": 0,
                    "Filo aşıldı": False, "Teslim edilemeyen sipariş": int(len(orders_for_date)),
                },
                "warnings": [f"Çözüm hatası: {e}"], "problem_by_region": {},
            }
    progress.progress(1.0, text="Tamamlandı.")

results = st.session_state["flo_results"]

# =============================================================================
# SUMMARY TABLE
# =============================================================================
if results:
    ordered_results = [results[str(d)] for d in dates_available if str(d) in results]
    summary_df = build_summary_dataframe(ordered_results)

    st.subheader("📊 Özet Tablo")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    flagged = summary_df[summary_df["Filo aşıldı"]]
    if not flagged.empty:
        warning_card(
            "Filo kapasitesi aşıldı: " + ", ".join(flagged["Tarih"].tolist())
        )

    total_dropped = sum(len(r.get("dropped_orders", [])) for r in ordered_results)
    if total_dropped:
        out_of_shift_count = sum(
            1 for r in ordered_results for d in r.get("dropped_orders", [])
            if d.get("Sebep", "").startswith("Vardiya dışı")
        )
        solver_dropped_count = total_dropped - out_of_shift_count
        warning_card(
            f"Toplam {total_dropped} sipariş teslim edilemedi — {out_of_shift_count} tanesi "
            f"vardiya (04:00-18:00) ile hiç örtüşmeyen bir zaman penceresine sahip (araç sayısı bunu "
            f"çözmez, veri/zaman penceresi kontrol edilmeli), {solver_dropped_count} tanesi ise "
            "çözücünün zaman/kapasite/filo kısıtları içinde yerleştiremediği siparişler."
        )

    all_warnings = []
    for r in ordered_results:
        for w in r.get("warnings", []):
            all_warnings.append(f"{r['summary']['Tarih']}: {w}")
    if all_warnings:
        with st.expander("⚠️ Uyarılar"):
            for w in all_warnings:
                st.write(f"- {w}")

    dropped_by_date = {
        r["summary"]["Tarih"]: r.get("dropped_orders", []) for r in ordered_results
    }
    excel_bytes = export_summary_excel(summary_df, dropped_by_date)
    st.download_button(
        "⬇️ Özeti Excel olarak indir", data=excel_bytes,
        file_name="flo_gunluk_planlama_ozet.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    # =========================================================================
    # MAP + PER-VEHICLE TABLE FOR THE SELECTED DATE
    # =========================================================================
    st.subheader("🗺️ Harita ve Araç Detayları")
    map_date_options = [d for d in dates_available if str(d) in results]
    if map_date_options:
        map_date = st.selectbox(
            "Haritada gösterilecek tarih", map_date_options,
            format_func=lambda d: d.strftime("%d.%m.%Y"), key="flo_map_date",
        )
        date_result = results[str(map_date)]

        if not date_result["vehicles"]:
            st.info("Bu tarih için araç ataması bulunamadı.")
        else:
            vehicle_labels = [f"{v['region']} Araç {v['vehicle_no']}" for v in date_result["vehicles"]]
            selected_labels = st.multiselect(
                "Araç filtresi (haritada ve tablolarda gösterilecek araçlar)",
                vehicle_labels, default=vehicle_labels, key="flo_vehicle_filter",
            )
            filtered_vehicles = [
                v for v, lbl in zip(date_result["vehicles"], vehicle_labels) if lbl in selected_labels
            ]
            date_result = {**date_result, "vehicles": filtered_vehicles}

            if not filtered_vehicles:
                st.info("Gösterilecek araç seçilmedi.")
            else:
                osrm_client = OSRMClient()
                with st.spinner("Rota çizgileri (OSRM) hazırlanıyor..."):
                    fmap = build_folium_map(date_result, osrm_client)
                _render_folium_safe(fmap, width=1100, height=650)

        vehicle_df = build_vehicle_table(date_result)
        if not vehicle_df.empty:
            st.dataframe(vehicle_df, use_container_width=True, hide_index=True)

        with st.expander("📍 Durak bazında detay (Teslimat Başlangıç / Teslimat Bitiş / Gerçek Varış)"):
            stop_df = build_stop_table(date_result)
            st.dataframe(stop_df, use_container_width=True, hide_index=True)

        if date_result.get("dropped_orders"):
            with st.expander(f"🚫 Teslim edilemeyen siparişler ({len(date_result['dropped_orders'])})"):
                st.dataframe(pd.DataFrame(date_result["dropped_orders"]), use_container_width=True, hide_index=True)
else:
    info_card(
        "Hazır",
        "Veriler yüklendi. Soldan tarih aralığı/tarih seçip 'Seçili tarihi çöz' veya "
        "'Aralıktaki tarihleri çöz' ile başlayın.",
        icon="▶️",
    )
