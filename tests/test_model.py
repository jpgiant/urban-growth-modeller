import numpy as np

from ugm.builtup import NODATA
from ugm.model import (
    balanced,
    blocks,
    calibration,
    distance_m,
    evaluate,
    fit,
    labels,
    predict,
    prior_shift,
    share_near,
    slope_deg,
    split_blocks,
)


def test_labels_candidates_and_confirmation():
    base = np.array([[0, 0, 1, 0, 0]], dtype=np.uint8)
    target = np.array([[1, 1, 1, NODATA, 0]], dtype=np.uint8)
    water = np.array([[False, False, False, False, True]])
    other = np.array([[1, 0, 1, 1, 1]], dtype=np.uint8)
    assert labels(base, target, water, []).tolist() == [[1, 1, -1, -1, -1]]
    assert labels(base, target, water, [other]).tolist() == [[1, 0, -1, -1, -1]]


def test_distance_and_share():
    built = np.zeros((5, 5), dtype=bool)
    built[2, 2] = True
    d = distance_m(built, 10)
    assert d[2, 2] == 0 and d[2, 4] == 20 and np.isclose(d[0, 0], np.hypot(20, 20))
    s = share_near(built, 10, 10)  # 3 x 3 window
    assert np.isclose(s[2, 2], 1 / 9) and s[0, 0] == 0


def test_distance_without_features_is_infinite():
    assert np.isinf(distance_m(np.zeros((2, 2), dtype=bool), 10)).all()


def test_slope_of_a_ramp():
    dem = np.tile(np.arange(5, dtype="float32") * 10, (5, 1))  # rises 10 m per 10 m pixel
    assert np.allclose(slope_deg(dem, 10), 45.0)


def test_blocks_and_split():
    b = blocks((4, 6), 2)
    assert b[0, 0] == b[1, 1] and b[0, 2] != b[0, 0] and len(np.unique(b)) == 6
    held = split_blocks(b.ravel(), 0.5, np.random.default_rng(0))
    assert len(held) == 3 and set(held) <= set(np.unique(b))


def test_balanced_sizes():
    pos, neg = np.arange(5), np.arange(100, 200)
    idx, y = balanced(pos, neg, 20, np.random.default_rng(0))
    assert len(idx) == 10 and y.sum() == 5 and set(idx[:5]) == set(pos)


def test_prior_shift_restores_rate():
    shift = prior_shift(0.5, 0.02)
    assert np.isclose(1 / (1 + np.exp(-shift)), 0.02)


def test_fit_recovers_direction():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4000, 2))
    p = 1 / (1 + np.exp(-(-2.0 * x[:, 0] + 0.0 * x[:, 1])))
    y = (rng.random(4000) < p).astype(int)
    m, mu, sd = fit(x, y)
    assert m.coef_[0][0] < -1.0 and abs(m.coef_[0][1]) < 0.3
    assert predict(m, mu, sd, np.array([[-2.0, 0.0]]))[0] > 0.9


def test_calibration_bins():
    p = np.linspace(0.01, 0.99, 1000)
    y = (np.random.default_rng(2).random(1000) < p).astype(int)
    cal = calibration(p, y, bins=5)
    assert len(cal) == 5 and sum(c["n"] for c in cal) == 1000
    assert all(abs(c["pred"] - c["obs"]) < 0.12 for c in cal)


def test_evaluate_beats_chance_on_synthetic_city():
    rng = np.random.default_rng(3)
    shape = (120, 120)
    built = np.zeros(shape, dtype=bool)
    built[50:70, 50:70] = True
    d = distance_m(built, 10)
    drivers = {"log_dist_built": np.log1p(d), "slope_deg": rng.random(shape).astype("float32")}
    p = 1 / (1 + np.exp(-(3.0 - 1.2 * np.log1p(d))))
    lab = np.where(built, -1, (rng.random(shape) < p).astype(np.int8)).astype(np.int8)
    res = evaluate(drivers, ["log_dist_built", "slope_deg"], lab, blocks(shape, 20), 0.3, 2000, 5000, rng)
    assert res["auc_full"] > 0.75 and res["auc_distance_only"] > 0.75
    assert 0 < res["growth_rate_train"] < 1



def test_run_writes_outputs(tmp_path, monkeypatch):
    import json

    import rioxarray  # noqa: F401
    import xarray as xr

    from ugm import model
    from ugm.config import get_city
    from ugm.io_cog import builtup_raster, write_cog

    city = get_city("mumbai")
    rng = np.random.default_rng(4)
    n = 120
    x = 280000 + 5 + 10 * np.arange(n)
    y = 2110000 - 5 - 10 * np.arange(n)
    a = np.zeros((n, n), dtype=np.uint8)
    a[50:70, 50:70] = 1
    d = distance_m(a == 1, 10)
    grow = rng.random((n, n)) < 1 / (1 + np.exp(-(3.0 - 1.2 * np.log1p(d))))
    b = np.where(grow | (a == 1), 1, 0).astype(np.uint8)
    for month, arr in (("2021-01", a), ("2025-01", b), ("2025-02", b)):
        da = xr.DataArray(arr, dims=("y", "x"), coords={"y": y, "x": x})
        write_cog(builtup_raster(da, city.epsg), tmp_path / "out" / "mumbai" / month / "builtup.tif", resampling="nearest")
    monkeypatch.setattr(model, "read_water", lambda *args: np.zeros((n, n), dtype=bool))
    monkeypatch.setattr(model, "load_dem", lambda *args: np.zeros((n, n), dtype="float32"))
    monkeypatch.setattr(model, "load_roads", lambda *args: np.eye(n, dtype=bool))
    sm = model.run(city, "2021-01", "2025-01", tmp_path / "out", tmp_path / "cache", tmp_path / "drivers",
                   n_samples=500, block_km=0.2, radar_label=False, log=lambda s: None)
    dest = tmp_path / "out" / "mumbai" / "model_2021-01_2025-01"
    assert sm["confirm_months"] == ["2025-02"] and sm["test"]["auc_full"] > 0.7
    prob = rioxarray.open_rasterio(dest / "growth_prob.tif").values[0]
    assert prob[60, 60] == model.PROB_NODATA and prob[0, 0] <= 100
    assert json.loads((dest / "model.json").read_text())["drivers"][0] == "log_dist_built"
    assert (dest / "growth_prob_h3_r9.parquet").exists()


def test_confirmed_cells_reads_gains_only(tmp_path):
    import h3
    import pandas as pd

    from ugm.config import get_city
    from ugm.model import confirmed_cells

    ids = [h3.latlng_to_cell(19.0 + i * 0.01, 72.9, 9) for i in range(3)]
    df = pd.DataFrame({"cell_id": ids, "builtup_delta": [0.3, -0.4, 0.2], "confirmed": [True, True, False]})
    (tmp_path / "mumbai").mkdir()
    df.to_parquet(tmp_path / "mumbai" / "change_2021-01_2025-01_r9.parquet")
    out = confirmed_cells(tmp_path, get_city("mumbai"), "2021-01", "2025-01")
    assert out.tolist() == [h3.str_to_int(ids[0])]


def test_overpass_falls_back_to_next_mirror():
    import requests

    from ugm import model

    calls = []

    class Resp:
        def __init__(self, ok):
            self.ok = ok

        def raise_for_status(self):
            if not self.ok:
                raise requests.HTTPError("504")

        def json(self):
            return {"elements": []}

    class Fake:
        RequestException = requests.RequestException

        @staticmethod
        def post(url, **kw):
            calls.append(url)
            return Resp(len(calls) > 1)

    assert model.overpass("q", Fake, rounds=1) == {"elements": []}
    assert calls == list(model.OVERPASS[:2])
