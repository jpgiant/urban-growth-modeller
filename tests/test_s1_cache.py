import numpy as np
import xarray as xr

from ugm.io_cog import load_composite, save_composite
from ugm.s1 import mean_db, to_db


def test_to_db():
    ds = xr.Dataset({"vv": ("x", np.array([0.01, 1.0, 0.0, -1.0], dtype="float32"))})
    db = to_db(ds)["vv"].values
    assert np.isclose(db[0], -20)
    assert np.isclose(db[1], 0)
    assert np.isnan(db[2]) and np.isnan(db[3])


def test_mean_db_skips_nan():
    ds = xr.Dataset({"vv": (("time", "x"), np.array([[-10.0, np.nan], [-20.0, np.nan]], dtype="float32"))})
    out = mean_db(ds)["vv"].values
    assert out[0] == -15
    assert np.isnan(out[1])


def test_composite_cache_roundtrip(tmp_path):
    coords = {"y": [3.5, 2.5, 1.5, 0.5], "x": [0.5, 1.5, 2.5, 3.5]}
    red = np.full((4, 4), 0.0765, dtype="float32")
    red[0, 0] = np.nan
    blue = np.full((4, 4), 0.1234, dtype="float32")
    comp = xr.Dataset({"red": (("y", "x"), red), "blue": (("y", "x"), blue)}, coords=coords)
    path = save_composite(comp, tmp_path / "c.tif", 32643)
    back = load_composite(path)
    assert list(back.data_vars) == ["red", "blue"]
    assert np.isnan(back["red"].values[0, 0])
    assert np.allclose(back["blue"].values, 0.1234, atol=1e-4)
