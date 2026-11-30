"""Cloud Optimized GeoTIFF output."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr

from ugm.indices import INT16_NODATA, to_int16


def _stack(ds: xr.Dataset, names: list[str]) -> xr.DataArray:
    out = xr.concat([ds[n] for n in names], dim="band").assign_coords(band=list(range(1, len(names) + 1)))
    out.name = None
    out.attrs = {"long_name": tuple(names)}
    return out


def rgb_uint8(comp: xr.Dataset, epsg: int, max_reflectance: float = 0.25) -> xr.DataArray:
    """True-colour stretch to 1-255; 0 = nodata."""
    rgb = _stack(comp, ["red", "green", "blue"])
    scaled = (rgb / max_reflectance * 254 + 1).clip(1, 255)
    out = scaled.fillna(0).astype(np.uint8)
    out.attrs = rgb.attrs
    return out.rio.write_crs(f"EPSG:{epsg}").rio.write_nodata(0)


def indices_int16(idx: xr.Dataset, epsg: int) -> xr.DataArray:
    """NDVI, NDBI, MNDWI x 10000 as int16; -32768 = nodata."""
    names = list(idx.data_vars)
    stacked = _stack(idx, names)
    out = to_int16(stacked)
    out.attrs = {"long_name": tuple(names), "scale_factor": 1 / 10000}
    return out.rio.write_crs(f"EPSG:{epsg}").rio.write_nodata(INT16_NODATA)


def write_cog(da: xr.DataArray, path: Path, resampling: str = "average") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    da.rio.to_raster(path, driver="COG", compress="DEFLATE", overview_resampling=resampling)
    return path
