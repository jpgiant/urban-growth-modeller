import dask
import numpy as np
import pandas as pd
import xarray as xr

from ugm.composite import median_composite
from ugm.mask import apply_scl_mask
from ugm.search import month_range

DROP = [0, 1, 3, 8, 9, 10, 11]


def scene():
    red = np.array(
        [[[0.1, 0.1], [0.1, 0.1]],
         [[0.9, 0.2], [0.2, 0.2]],
         [[0.3, 0.3], [0.3, 0.3]]],
        dtype="float32",
    )
    scl = np.array(
        [[[4, 4], [4, 9]],
         [[9, 4], [4, 9]],
         [[4, 4], [4, 9]]],
        dtype="uint8",
    )
    dims = ("time", "y", "x")
    coords = {"time": pd.date_range("2025-01-01", periods=3, freq="5D"), "y": [1, 0], "x": [0, 1]}
    return xr.Dataset({"red": (dims, red), "scl": (dims, scl)}, coords=coords)


def test_mask_drops_cloud_and_scl():
    m = apply_scl_mask(scene(), DROP)
    assert "scl" not in m
    assert np.isnan(m["red"].isel(time=1, y=0, x=0))
    assert m["red"].isel(time=1, y=0, x=1) == np.float32(0.2)


def test_median_ignores_masked_values():
    comp, valid = median_composite(apply_scl_mask(scene(), DROP).chunk({"time": 1}))
    comp, valid = dask.compute(comp, valid)
    assert np.isclose(comp["red"].isel(y=0, x=0), 0.2)
    assert np.isclose(comp["red"].isel(y=0, x=1), 0.2)
    assert np.isnan(comp["red"].isel(y=1, x=1))
    assert float(valid) == 0.75


def test_month_range():
    assert month_range("2025-01") == "2025-01-01/2025-01-31"
    assert month_range("2024-02") == "2024-02-01/2024-02-29"
