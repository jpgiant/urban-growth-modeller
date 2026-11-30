"""Monthly compositing."""

from __future__ import annotations

import xarray as xr


def median_composite(ds: xr.Dataset) -> tuple[xr.Dataset, xr.DataArray]:
    """Per-pixel median over time, and the share of pixels with at least one valid value (lazy)."""
    ds = ds.chunk({"time": -1})
    comp = ds.median(dim="time", skipna=True)
    first = next(iter(comp.data_vars))
    valid = comp[first].notnull().mean()
    return comp, valid
