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
from ugm.io_cog import read_backscatter, read_indices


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

    Backscatter is averaged in linear power and converted back to dB.
    """
    valid = mask != NODATA
    df = pd.DataFrame(
        {
            "cell": cells[valid],
            "built": (mask[valid] == 1).astype("float32"),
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
            "builtup_share": g["built"].mean(),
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
    float_cols = ["builtup_share", "ndvi_mean", "ndbi_mean", "mndwi_mean", "vv_mean_db"]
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


def stats(city: City, month: str, out_root: Path, res: int = 9) -> tuple[pd.DataFrame, Path]:
    src = out_root / city.key / month
    mask = rioxarray.open_rasterio(src / "builtup.tif").isel(band=0, drop=True)
    idx = read_indices(src / "indices.tif")
    s1 = read_backscatter(src / "s1_vv_vh.tif")
    shape = mask.shape
    if idx["ndvi"].shape != shape or s1["vv"].shape != shape:
        raise SystemExit("grid mismatch between mask, indices and radar")

    cells = pixel_cells(mask.x.values, mask.y.values, city.epsg, res)
    df = aggregate(
        cells.ravel(),
        mask.values.ravel(),
        idx["ndvi"].values.ravel(),
        idx["ndbi"].values.ravel(),
        idx["mndwi"].values.ravel(),
        s1["vv"].values.ravel(),
    )
    df.insert(1, "city", city.key)
    df.insert(2, "month", month)
    df.insert(3, "h3_res", np.int8(res))
    path = src / f"h3_r{res}.parquet"
    df.to_parquet(path, compression="zstd", index=False)
    hex_polygons(df).to_file(path.with_suffix(".gpkg"), driver="GPKG")
    return df, path
