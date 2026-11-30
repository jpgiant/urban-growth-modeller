"""Cloud and shadow masking from the Sentinel-2 SCL band."""

from __future__ import annotations

import xarray as xr


def scl_keep(scl: xr.DataArray, drop_classes: list[int]) -> xr.DataArray:
    """True where the pixel is usable."""
    return ~scl.isin(drop_classes)


def apply_scl_mask(ds: xr.Dataset, drop_classes: list[int], scl: str = "scl") -> xr.Dataset:
    keep = scl_keep(ds[scl], drop_classes)
    return ds.drop_vars(scl).where(keep)
