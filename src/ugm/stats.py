"""Per-cell statistics on an H3 grid."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import h3
import h3.api.basic_int as h3i
import numpy as np
import pandas as pd
import rioxarray
from pyproj import Transformer
from shapely.geometry import Polygon

from ugm.builtup import NODATA
from ugm.config import City
from ugm.indices import compute_indices
from ugm.io_cog import load_composite, read_backscatter, read_indices

WATER_MNDWI = 0.0  # same water gate as the built-up mask (mndwi_max)


def pixel_cells(x: np.ndarray, y: np.ndarray, epsg: int, res: int, rows: int = 256) -> np.ndarray:
    """H3 cell index (uint64) of every pixel centre, shape (len(y), len(x))."""
    t = Transformer.from_crs(epsg, 4326, always_xy=True)
    out = np.empty((len(y), len(x)), dtype=np.uint64)
    for i in range(0, len(y), rows):
        xs, ys = np.meshgrid(x, y[i : i + rows])
        lon, lat = t.transform(xs.ravel(), ys.ravel())
        cells = [h3i.latlng_to_cell(a, b, res) for a, b in zip(lat.tolist(), lon.tolist())]
        out[i : i + xs.shape[0]] = np.array(cells, dtype=np.uint64).reshape(xs.shape)
    return out


def aggregate(
    cells: np.ndarray,
    mask: np.ndarray,
    ndvi: np.ndarray,
    ndbi: np.ndarray,
    mndwi: np.ndarray,
    vv: np.ndarray,
) -> pd.DataFrame:
    """One row per cell from flat pixel arrays; no-data pixels are skipped.

    n_land counts valid pixels with MNDWI under WATER_MNDWI; builtup_share_land is built-up
    pixels over land pixels (NaN for all-water cells). Backscatter is averaged in linear power
    and converted back to dB.
    """
    valid = mask != NODATA
    df = pd.DataFrame(
        {
            "cell": cells[valid],
            "built": (mask[valid] == 1).astype("float32"),
            "land": (mndwi[valid] < WATER_MNDWI).astype("int32"),
            "ndvi": ndvi[valid],
            "ndbi": ndbi[valid],
            "mndwi": mndwi[valid],
            "vv_lin": np.power(10.0, vv[valid] / 10.0),
        }
    )
    g = df.groupby("cell", sort=True)
    out = pd.DataFrame(
        {
            "n_valid": g.size().astype("int32"),
            "n_land": g["land"].sum().astype("int32"),
            "builtup_share": g["built"].mean(),
            "builtup_share_land": g["built"].sum() / g["land"].sum().replace(0, np.nan),
            "ndvi_mean": g["ndvi"].mean(),
            "ndbi_mean": g["ndbi"].mean(),
            "mndwi_mean": g["mndwi"].mean(),
            "vv_mean_db": 10.0 * np.log10(g["vv_lin"].mean()),
        }
    ).reset_index()
    ids = [h3i_to_str(c) for c in out["cell"]]
    centres = [h3.cell_to_latlng(i) for i in ids]
    out.insert(0, "cell_id", ids)
    out["lat"] = [c[0] for c in centres]
    out["lon"] = [c[1] for c in centres]
    float_cols = ["builtup_share", "builtup_share_land", "ndvi_mean", "ndbi_mean", "mndwi_mean", "vv_mean_db"]
    out[float_cols] = out[float_cols].astype("float32")
    return out.drop(columns="cell")


def h3i_to_str(cell) -> str:
    return h3.int_to_str(int(cell))


def hex_polygons(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """Statistics table with each cell's hexagon as a WGS84 polygon."""
    shapes = [
        Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(i)]) for i in df["cell_id"]
    ]
    return gpd.GeoDataFrame(df, geometry=shapes, crs=4326)


def compute_stats(city: City, month: str, mask, idx, s1, res: int = 9) -> pd.DataFrame:
    """Per-cell table from in-memory mask, indices and radar (radar may be None)."""
    cells = pixel_cells(mask.x.values, mask.y.values, city.epsg, res)
    vv = (
        s1["vv"].values.ravel()
        if s1 is not None
        else np.full(mask.size, np.nan, dtype="float32")
    )
    df = aggregate(
        cells.ravel(),
        mask.values.ravel(),
        idx["ndvi"].values.ravel(),
        idx["ndbi"].values.ravel(),
        idx["mndwi"].values.ravel(),
        vv,
    )
    df.insert(1, "city", city.key)
    df.insert(2, "month", month)
    df.insert(3, "h3_res", np.int8(res))
    return df


def write_stats(df: pd.DataFrame, out_dir: Path, res: int = 9, gpkg: bool = True) -> Path:
    path = Path(out_dir) / f"h3_r{res}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="zstd", index=False)
    if gpkg:
        hex_polygons(df).to_file(path.with_suffix(".gpkg"), driver="GPKG")
    return path


def stats(city: City, month: str, out_root: Path, res: int = 9) -> tuple[pd.DataFrame, Path]:
    src = out_root / city.key / month
    mask = rioxarray.open_rasterio(src / "builtup.tif").isel(band=0, drop=True)
    idx = read_indices(src / "indices.tif")
    s1 = read_backscatter(src / "s1_vv_vh.tif")
    if idx["ndvi"].shape != mask.shape or s1["vv"].shape != mask.shape:
        raise SystemExit("grid mismatch between mask, indices and radar")
    df = compute_stats(city, month, mask, idx, s1, res)
    return df, write_stats(df, src, res)


def land_counts(cells: np.ndarray, mask: np.ndarray, mndwi: np.ndarray) -> pd.DataFrame:
    """cell_id and n_land from flat pixel arrays; no-data pixels are skipped."""
    valid = mask != NODATA
    land = pd.Series((mndwi[valid] < WATER_MNDWI).astype("int32"), index=cells[valid])
    n = land.groupby(level=0, sort=True).sum()
    return pd.DataFrame({"cell_id": [h3i_to_str(c) for c in n.index], "n_land": n.values.astype("int32")})


def add_land(df: pd.DataFrame, land: pd.DataFrame) -> pd.DataFrame:
    """Existing H3 table with n_land and builtup_share_land added (replaced if present)."""
    out = df.drop(columns=["n_land", "builtup_share_land"], errors="ignore").merge(land, on="cell_id", how="left")
    out["n_land"] = out["n_land"].fillna(0).astype("int32")
    built = out["builtup_share"] * out["n_valid"]
    out["builtup_share_land"] = (built / out["n_land"].replace(0, np.nan)).astype("float32")
    cols = list(df.columns.drop(["n_land", "builtup_share_land"], errors="ignore"))
    i = cols.index("n_valid") + 1
    cols[i:i] = ["n_land"]
    j = cols.index("builtup_share") + 1
    cols[j:j] = ["builtup_share_land"]
    return out[cols]


def land_month(city: City, month: str, out_root: Path, cache_root: Path, res: int = 9) -> str:
    """Add land columns to one month's H3 table from the cached composite and the mask; no download."""
    src = Path(out_root) / city.key / month
    table = src / f"h3_r{res}.parquet"
    cache = Path(cache_root) / city.key / month / "s2_composite.tif"
    if not table.exists():
        return "no H3 table"
    if not cache.exists():
        return "no cached composite"
    mask = rioxarray.open_rasterio(src / "builtup.tif").isel(band=0, drop=True)
    mndwi = compute_indices(load_composite(cache))["mndwi"]
    if mndwi.shape != mask.shape:
        return "grid mismatch"
    cells = pixel_cells(mask.x.values, mask.y.values, city.epsg, res)
    land = land_counts(cells.ravel(), mask.values.ravel(), mndwi.values.ravel())
    df = add_land(pd.read_parquet(table), land)
    write_stats(df, src, res, gpkg=table.with_suffix(".gpkg").exists())
    return "ok"


def land_city(city: City, out_root: Path, cache_root: Path, res: int = 9):
    """Yield (month, status) for each month folder as it is processed."""
    base = Path(out_root) / city.key
    for d in sorted(base.iterdir()):
        if d.is_dir():
            yield d.name, land_month(city, d.name, out_root, cache_root, res)
