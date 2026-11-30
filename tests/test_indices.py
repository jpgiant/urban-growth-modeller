import numpy as np
import xarray as xr

from ugm.indices import INT16_NODATA, compute_indices, normalized_difference, to_int16


def da(values):
    return xr.DataArray(np.array(values, dtype="float32"), dims=("x",))


def test_normalized_difference_values():
    nd = normalized_difference(da([0.40, 0.2, 0.0]), da([0.04, 0.2, 0.0]))
    assert np.isclose(nd[0], 0.818, atol=1e-3)
    assert nd[1] == 0
    assert np.isnan(nd[2])


def test_negative_reflectance_is_clipped():
    nd = normalized_difference(da([0.3]), da([-0.01]))
    assert nd[0] == 1


def test_compute_indices_surfaces():
    ds = xr.Dataset(
        {
            "green": da([0.08, 0.05]),
            "red": da([0.04, 0.03]),
            "nir": da([0.40, 0.02]),
            "swir16": da([0.20, 0.01]),
        }
    )
    idx = compute_indices(ds)
    veg, water = 0, 1
    assert idx["ndvi"][veg] > 0.8
    assert idx["ndbi"][veg] < 0
    assert idx["mndwi"][water] > 0.6


def test_to_int16():
    out = to_int16(da([0.8181, -1.0, np.nan]))
    assert out.dtype == np.int16
    assert list(out.values) == [8181, -10000, INT16_NODATA]
