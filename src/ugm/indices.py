"""Spectral indices."""

from __future__ import annotations

import numpy as np
import xarray as xr


def normalized_difference(a: xr.DataArray, b: xr.DataArray) -> xr.DataArray:
    """(a - b) / (a + b); NaN where a + b <= 0."""
    a = a.clip(min=0)
    b = b.clip(min=0)
    total = a + b
    nd = (a - b) / total.where(total > 0)
    return nd.clip(-1, 1).astype("float32")


def compute_indices(ds: xr.Dataset) -> xr.Dataset:
    """NDVI, NDBI and MNDWI from Sentinel-2 reflectance."""
    return xr.Dataset(
        {
            "ndvi": normalized_difference(ds["nir"], ds["red"]),
            "ndbi": normalized_difference(ds["swir16"], ds["nir"]),
            "mndwi": normalized_difference(ds["green"], ds["swir16"]),
        },
        attrs=ds.attrs,
    )


INT16_SCALE = 10000
INT16_NODATA = np.int16(-32768)


def to_int16(da: xr.DataArray) -> xr.DataArray:
    """Index x 10000 as int16; NaN -> -32768."""
    return (da * INT16_SCALE).round().fillna(INT16_NODATA).astype(np.int16)
