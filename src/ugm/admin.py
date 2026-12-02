"""Admin-unit statistics: geoBoundaries polygons, with H3 cells assigned by their centre."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from ugm.config import City

API = "https://www.geoboundaries.org/api/current/gbOpen/{iso3}/{level}/"
META_KEYS = ["boundaryID", "boundaryName", "boundaryType", "boundarySource", "boundaryLicense",
             "boundaryYearRepresented", "buildDate", "gjDownloadURL"]
INDEX_COLS = ["ndvi_mean", "ndbi_mean", "mndwi_mean"]


def fetch_units(city: City, folder: Path, refresh: bool = False) -> gpd.GeoDataFrame:
    """geoBoundaries polygons for the city's country and level, downloaded once into folder."""
    import requests

    stem = Path(folder) / f"{city.admin_iso3}_{city.admin_level}"
    gj, meta = stem.with_suffix(".geojson"), stem.with_suffix(".json")
    if refresh or not gj.exists():
        r = requests.get(API.format(iso3=city.admin_iso3, level=city.admin_level), timeout=60)
        r.raise_for_status()
        info = r.json()
        data = requests.get(info["gjDownloadURL"], timeout=300)
        data.raise_for_status()
        gj.parent.mkdir(parents=True, exist_ok=True)
        gj.write_bytes(data.content)
        meta.write_text(json.dumps({k: info.get(k) for k in META_KEYS}, indent=2), encoding="utf-8")
    return gpd.read_file(gj)


def clip_units(units: gpd.GeoDataFrame, city: City, min_km2: float = 1.0) -> gpd.GeoDataFrame:
    """Units cut to the city box; slivers under min_km2 dropped. Area in the city's UTM zone."""
    frame = box(*city.bbox)
    u = units.to_crs(4326)
    u = u[u.intersects(frame)].copy()
    u["geometry"] = u.geometry.intersection(frame)
    u["unit_km2"] = u.to_crs(city.epsg).area / 1e6
    u = u[u["unit_km2"] >= min_km2]
    u = u.rename(columns={"shapeID": "admin_id", "shapeName": "admin_name"})
    return u[["admin_id", "admin_name", "unit_km2", "geometry"]].reset_index(drop=True)


def assign_cells(cells: pd.DataFrame, units: gpd.GeoDataFrame) -> pd.Series:
    """admin_id of the unit containing each cell centre (NaN outside every unit), indexed by cell_id."""
    c = cells.drop_duplicates("cell_id")
    pts = gpd.GeoDataFrame(c[["cell_id"]], geometry=gpd.points_from_xy(c["lon"], c["lat"]), crs=4326)
    j = gpd.sjoin(pts, units[["admin_id", "geometry"]], how="left", predicate="within")
    return j.drop_duplicates("cell_id").set_index("cell_id")["admin_id"]


def unit_stats(h3: pd.DataFrame, units: gpd.GeoDataFrame) -> pd.DataFrame:
    """One row per unit and month; means weighted by valid pixels, VV averaged in linear power.

    With n_land present, builtup_share_land is built-up pixels over land pixels and land_km2 the land observed.
    """
    df = h3.copy()
    df["admin_id"] = df["cell_id"].map(assign_cells(df, units))
    df = df.dropna(subset=["admin_id"])
    w = df["n_valid"].astype("float64")
    parts = {"_w": w, "_built": df["builtup_share"] * w}
    if "n_land" in df:
        parts["_land"] = df["n_land"].astype("float64")
    for c in INDEX_COLS:
        parts[f"_{c}"] = df[c] * w
    has_vv = df["vv_mean_db"].notna()
    parts["_vv_w"] = w.where(has_vv, 0.0)
    parts["_vv"] = (np.power(10.0, df["vv_mean_db"] / 10.0) * w).where(has_vv, 0.0)
    df = df.assign(**parts)
    g = df.groupby(["month", "admin_id"], sort=True)
    out = g.agg(
        cells=("cell_id", "size"),
        n_valid=("n_valid", "sum"),
        **{k: (k, "sum") for k in parts},
    ).reset_index()
    out["builtup_share"] = out["_built"] / out["_w"]
    floats = ["builtup_share"]
    if "_land" in out:
        out["builtup_share_land"] = out["_built"] / out["_land"].replace(0.0, np.nan)
        out["land_km2"] = out["_land"] * 1e-4
        floats += ["builtup_share_land", "land_km2"]
    for c in INDEX_COLS:
        out[c] = out[f"_{c}"] / out["_w"]
    out["vv_mean_db"] = 10.0 * np.log10(out["_vv"] / out["_vv_w"].replace(0.0, np.nan))
    if "month_usable" in df:
        out = out.merge(df.groupby("month")["month_usable"].first().reset_index(), on="month", how="left")
    out = out.drop(columns=list(parts)).merge(units[["admin_id", "admin_name", "unit_km2"]], on="admin_id")
    out["observed_km2"] = out["n_valid"] * 1e-4
    out["coverage"] = (out["observed_km2"] / out["unit_km2"]).clip(upper=1.0)
    floats += [*INDEX_COLS, "vv_mean_db", "unit_km2", "observed_km2", "coverage"]
    out[floats] = out[floats].astype("float32")
    first = ["month", "admin_id", "admin_name"]
    return out[first + [c for c in out.columns if c not in first]]


def admin(city: City, stats_root: Path, admin_folder: Path, refresh: bool = False) -> tuple[pd.DataFrame, gpd.GeoDataFrame, Path]:
    """Per-unit monthly table from the stacked H3 file written by `ugm collect`."""
    if city.admin_level is None:
        raise SystemExit(f"{city.key}: no admin_level in cities.toml; this city is reported on H3 only")
    h3_file = Path(stats_root) / "h3" / f"{city.key}.parquet"
    if not h3_file.exists():
        raise SystemExit(f"missing {h3_file}; run `ugm collect --city {city.key}` first")
    units = clip_units(fetch_units(city, admin_folder, refresh), city)
    df = unit_stats(pd.read_parquet(h3_file), units)
    out = Path(stats_root) / "admin" / f"{city.key}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, compression="zstd", index=False)
    units.to_file(out.with_name(f"{city.key}_units.geojson"), driver="GeoJSON")
    return df, units, out
