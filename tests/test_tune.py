import numpy as np

from ugm.tune import block_split, f1_counts, sweep


def test_block_split_alternates():
    m = block_split((4, 4), block=2)
    assert m.tolist() == [
        [True, True, False, False],
        [True, True, False, False],
        [False, False, True, True],
        [False, False, True, True],
    ]


def test_f1_counts():
    pred = np.array([1, 1, 1, 0], dtype=bool)
    ref = np.array([1, 1, 0, 1], dtype=bool)
    f1, precision, recall = f1_counts(pred, ref)
    assert np.isclose(precision, 2 / 3)
    assert np.isclose(recall, 2 / 3)
    assert np.isclose(f1, 2 / 3)


def test_sweep_finds_separating_threshold():
    ndvi = np.array([0.1, 0.3, 0.4, 0.6], dtype="float32")
    ndbi = np.full(4, 0.1, dtype="float32")
    mndwi = np.full(4, -0.5, dtype="float32")
    vv = np.full(4, np.nan, dtype="float32")
    ref = np.array([True, True, False, False])
    grid = {"ndvi_max": [0.2, 0.35, 0.5], "ndbi_min": [0.0], "vv_min_db": [-np.inf]}
    best = sweep(ndvi, ndbi, mndwi, vv, ref, 0.0, grid)[0]
    assert best["ndvi_max"] == 0.35
    assert best["f1"] == 1.0
    assert best["vv_min_db"] is None


def test_sweep_radar_veto():
    ndvi = np.full(3, 0.1, dtype="float32")
    ndbi = np.full(3, 0.1, dtype="float32")
    mndwi = np.full(3, -0.5, dtype="float32")
    vv = np.array([-4.0, -15.0, np.nan], dtype="float32")
    ref = np.array([True, False, True])
    grid = {"ndvi_max": [0.3], "ndbi_min": [0.0], "vv_min_db": [-np.inf, -10.0]}
    best = sweep(ndvi, ndbi, mndwi, vv, ref, 0.0, grid)[0]
    assert best["vv_min_db"] == -10.0
    assert best["f1"] == 1.0


def test_evaluate_scores_each_city(monkeypatch, tmp_path):
    import ugm.tune as tune_mod
    from ugm.config import get_city

    arrays = {
        "ndvi": np.array([[0.1, 0.4], [0.1, 0.4]], dtype="float32"),
        "ndbi": np.full((2, 2), 0.1, dtype="float32"),
        "mndwi": np.full((2, 2), -0.5, dtype="float32"),
        "vv": np.full((2, 2), -5.0, dtype="float32"),
    }
    ref = np.array([[True, True], [False, False]])
    valid = np.ones((2, 2), dtype=bool)
    monkeypatch.setattr(tune_mod, "load_arrays", lambda c, m, o: (arrays, ref, valid, 2021))
    monkeypatch.setattr(tune_mod, "block_split", lambda shape: np.zeros(shape, dtype=bool))
    rows = tune_mod.evaluate([get_city("mumbai")], "2021-01", tmp_path, {"ndvi_max": 0.5})
    assert rows[0]["candidate"]["tp"] == 2 and rows[0]["current"]["tp"] == 1
