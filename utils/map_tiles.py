# utils/map_tiles.py
"""Shared basemap tile configuration for folium maps.

Carto's Basemaps CDN requires the `key` query param on the
`rastertiles/voyager` (and other) endpoints, e.g.:
    https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png?key=YOUR_KEY
Without a valid key it silently returns a 200 OK "API KEY REQUIRED" watermark
tile instead of an error, so the key must be passed exactly like this
(verified by diffing tile bytes with/without a valid key).

Plain OpenStreetMap tiles (tile.openstreetmap.org) are NOT used as a fallback
here because their usage policy blocks automated/cloud traffic (403 "Access
blocked" tiles), which is worse than requiring a Carto key.
"""

import os

import streamlit as st

_DEFAULT_CARTO_API_KEY = "cb1_3lmm_1_0cd0a2871a4c7f39be7e9e71"


def _get_streamlit_secret(name: str):
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def get_carto_tile_config():
    """Returns (tiles_url, attribution) for a folium.Map(tiles=..., attr=...) call."""
    api_key = (
        _get_streamlit_secret("CARTO_API_KEY")
        or os.getenv("CARTO_API_KEY")
        or _DEFAULT_CARTO_API_KEY
    )
    tiles_url = f"https://basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}.png?key={api_key}"
    attr = '&copy; <a href="https://carto.com/attributions">CARTO</a>'
    return tiles_url, attr

