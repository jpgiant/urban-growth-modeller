import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from ugm.admin import assign_cells, clip_units, unit_stats
from ugm.config import City

CITY = City(key="x", name="X", country="IN", bbox=(72.8, 18.9, 73.0, 19.1), epsg=32643,
            baseline="2021-01", start="2024-01", dry_months=[1], admin_level="ADM3", admin_iso3="IND")


def units():
    return gpd.GeoDataFrame(
        {"admin_id": ["w", "e"], "admin_name": ["West", "East"], "unit_km2": [100.0, 100.0]},
        geometry=[box(72.8, 18.9, 72.9, 19.1), box(72.9, 18.9, 73.0, 19.1)],
        crs=4326,
    )


def cells(month, shares, vv):
    return pd.DataFrame({
        "cell_id": ["a", "b", "c"], "month": month, "lat": [19.0, 19.0, 19.0], "lon": [72.85, 72.86, 72.95],
        "n_valid": [900, 100, 1000], "builtup_share": shares, "ndvi_mean": 0.2, "ndbi_mean": 0.0,
        "mndwi_mean": -0.3, "vv_mean_db": vv,
    })


def test_cells_assigned_by_centre():
    a = assign_cells(cells("2021-01", [0, 0, 0], [-5, -5, -5]), units())
    assert a["a"] == "w" and a["b"] == "w" and a["c"] == "e"


def test_unit_stats_weighted_and_vv_in_linear_power():
    t = unit_stats(cells("2021-01", [0.2, 1.0, 0.5], [-10.0, 0.0, np.nan]), units()).set_index("admin_id")
    assert np.isclose(t.loc["w", "builtup_share"], (0.2 * 900 + 1.0 * 100) / 1000)
    assert np.isclose(t.loc["w", "vv_mean_db"], 10 * np.log10((0.1 * 900 + 1.0 * 100) / 1000), atol=1e-4)
    assert np.isnan(t.loc["e", "vv_mean_db"])
    assert t.loc["w", "cells"] == 2 and t.loc["e", "admin_name"] == "East"


def test_land_share_uses_land_pixels():
    t = unit_stats(cells("2021-01", [0.2, 1.0, 0.5], [-10.0, 0.0, np.nan]).assign(n_land=[450, 100, 1000]), units())
    t = t.set_index("admin_id")
    assert np.isclose(t.loc["w", "builtup_share_land"], (0.2 * 900 + 1.0 * 100) / 550)
    assert np.isclose(t.loc["w", "land_km2"], 0.055)
    assert np.isclose(t.loc["e", "builtup_share_land"], 0.5)


def test_clip_drops_units_outside_and_slivers():
    raw = gpd.GeoDataFrame(
        {"shapeID": ["in", "out", "edge"], "shapeName": ["In", "Out", "Edge"]},
        geometry=[box(72.85, 18.95, 72.95, 19.05), box(74, 20, 75, 21), box(72.9995, 19.05, 73.2, 19.2)],
        crs=4326,
    )
    u = clip_units(raw, CITY)
    assert list(u["admin_id"]) == ["in"]
    assert 100 < u.loc[0, "unit_km2"] < 120
