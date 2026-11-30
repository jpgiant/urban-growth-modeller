import numpy as np
import xarray as xr

from ugm.builtup import NODATA, builtup_mask
from ugm.validate import confusion

PARAMS = {"ndbi_min": 0.0, "ndvi_max": 0.3, "mndwi_max": 0.0, "vv_min_db": -8.0}
COORDS = {"y": [0.5], "x": [0.5, 1.5, 2.5, 3.5, 4.5]}


def grid(values):
    return xr.DataArray(np.array([values], dtype="float32"), dims=("y", "x"), coords=COORDS)


def idx():
    # built-up, vegetation, water, bare soil, nodata
    return xr.Dataset(
        {
            "ndvi": grid([0.15, 0.8, -0.2, 0.14, np.nan]),
            "ndbi": grid([0.08, -0.3, -0.3, 0.14, np.nan]),
            "mndwi": grid([-0.3, -0.4, 0.6, -0.4, np.nan]),
        }
    )


def test_optical_rule():
    m = builtup_mask(idx(), PARAMS).values[0]
    assert list(m) == [1, 0, 0, 1, NODATA]


def test_radar_veto_and_missing_radar():
    vv = xr.Dataset({"vv": grid([-4.0, -4.0, -20.0, -14.0, -5.0])})
    m = builtup_mask(idx(), PARAMS, vv).values[0]
    assert list(m) == [1, 0, 0, 0, NODATA]
    vv_missing = xr.Dataset({"vv": grid([np.nan] * 5)})
    assert list(builtup_mask(idx(), PARAMS, vv_missing).values[0]) == [1, 0, 0, 1, NODATA]


def test_confusion_scores():
    pred = np.array([1, 1, 1, 0, 0, 0, 1], dtype=bool)
    ref = np.array([1, 1, 0, 0, 0, 1, 0], dtype=bool)
    valid = np.array([1, 1, 1, 1, 1, 1, 0], dtype=bool)
    r = confusion(pred, ref, valid)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 2)
    assert r["pixels"] == 6
    assert np.isclose(r["overall_accuracy"], 4 / 6)
    assert np.isclose(r["precision"], 2 / 3)
    assert np.isclose(r["f1"], 2 / 3)
