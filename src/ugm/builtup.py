"""Rule-based built-up mask."""

from __future__ import annotations

import xarray as xr

NODATA = 255


def builtup_mask(idx: xr.Dataset, params: dict, s1: xr.Dataset | None = None) -> xr.DataArray:
    """1 = built-up, 0 = not built-up, 255 = no data."""
    rule = (
        (idx["mndwi"] < params["mndwi_max"])
        & (idx["ndvi"] < params["ndvi_max"])
        & (idx["ndbi"] > params["ndbi_min"])
    )
    if s1 is not None:
        vv = s1["vv"].assign_coords(x=idx["ndvi"].x, y=idx["ndvi"].y)
        rule = rule & ((vv > params["vv_min_db"]) | vv.isnull())
    valid = idx["ndvi"].notnull() & idx["ndbi"].notnull() & idx["mndwi"].notnull()
    return rule.astype("uint8").where(valid, NODATA).astype("uint8")
