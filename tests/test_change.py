import pandas as pd

from ugm.change import compare, summarize


def table(rows):
    return pd.DataFrame(
        rows,
        columns=["cell_id", "lat", "lon", "n_valid", "builtup_share", "ndvi_mean"],
    )


def test_compare_deltas_and_partial_cells():
    a = table([("c1", 0, 0, 1000, 0.10, 0.4), ("c2", 0, 0, 1000, 0.50, 0.3), ("c3", 0, 0, 10, 0.0, 0.5)])
    b = table([("c1", 0, 0, 1000, 0.60, 0.2), ("c2", 0, 0, 1000, 0.40, 0.3), ("c3", 0, 0, 1000, 1.0, 0.1)])
    m = compare(a, b).set_index("cell_id")
    assert set(m.index) == {"c1", "c2"}
    assert abs(m.loc["c1", "builtup_delta"] - 0.5) < 1e-6
    assert abs(m.loc["c2", "builtup_delta"] + 0.1) < 1e-6
    assert abs(m.loc["c1", "builtup_km2_delta"] - 0.5 * 1000 * 1e-4) < 1e-6


def test_summary_counts():
    a = table([("c1", 0, 0, 1000, 0.1, 0.4), ("c2", 0, 0, 1000, 0.5, 0.3), ("c3", 0, 0, 1000, 0.5, 0.3)])
    b = table([("c1", 0, 0, 1000, 0.6, 0.4), ("c2", 0, 0, 1000, 0.2, 0.3), ("c3", 0, 0, 1000, 0.5, 0.3)])
    s = summarize(compare(a, b), threshold=0.2)
    assert s["cells"] == 3
    assert (s["gained"], s["lost"]) == (1, 1)
    assert abs(s["net_builtup_km2"] - (0.5 - 0.3 + 0.0) * 1000 * 1e-4) < 1e-6


def test_window_table_median(tmp_path):
    import numpy as np

    from ugm.change import window_table

    for month, share in (("2024-01", 0.1), ("2024-02", 0.9), ("2024-03", 0.2), ("2024-04", 0.15)):
        d = tmp_path / month
        d.mkdir()
        t = table([("c1", 1.0, 2.0, 1000, share, 0.3), ("c2", 1.0, 2.0, 1000, 0.5, 0.3)])
        t.to_parquet(d / "h3_r9.parquet")
    out, used = window_table(tmp_path, ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05"])
    assert used == ["2024-01", "2024-02", "2024-03", "2024-04"]
    row = out.set_index("cell_id").loc["c1"]
    assert np.isclose(row["builtup_share"], 0.175)
    assert row["n_months"] == 4


def test_confirm_needs_matching_radar():
    from ugm.change import confirm

    a = table([("g", 0, 0, 1000, 0.1, 0.3), ("n", 0, 0, 1000, 0.5, 0.2), ("l", 0, 0, 1000, 0.6, 0.2)])
    b = table([("g", 0, 0, 1000, 0.6, 0.2), ("n", 0, 0, 1000, 0.2, 0.3), ("l", 0, 0, 1000, 0.2, 0.2)])
    a["vv_mean_db"] = [-12.0, -6.0, -5.0]
    b["vv_mean_db"] = [-7.0, -6.5, -9.0]
    m = confirm(compare(a, b), 1.0).set_index("cell_id")
    assert m.loc["g", "confirmed"] and m.loc["l", "confirmed"]
    assert not m.loc["n", "confirmed"]
    s = summarize(m.reset_index())
    assert abs(s["confirmed"]["net_km2"] - (0.5 - 0.4) * 1000 * 1e-4) < 1e-6
    assert (s["confirmed"]["gained"], s["confirmed"]["lost"]) == (1, 1)


def test_loss_needs_ndbi_fall():
    from ugm.change import confirm

    a = table([("real", 0, 0, 1000, 0.8, 0.2), ("rough", 0, 0, 1000, 0.8, 0.2)])
    b = table([("real", 0, 0, 1000, 0.2, 0.3), ("rough", 0, 0, 1000, 0.2, 0.3)])
    a["vv_mean_db"], b["vv_mean_db"] = [-3.0, -3.0], [-7.0, -7.0]
    a["ndbi_mean"], b["ndbi_mean"] = [0.10, 0.04], [-0.10, 0.04]
    m = confirm(compare(a, b)).set_index("cell_id")
    assert m.loc["real", "confirmed"] and not m.loc["rough", "confirmed"]


def test_densified_counts_built_cells_without_share_gain():
    from ugm.change import confirm

    a = table([("dense", 0, 0, 1000, 0.6, 0.2), ("new", 0, 0, 1000, 0.0, 0.3), ("open", 0, 0, 1000, 0.0, 0.3)])
    b = table([("dense", 0, 0, 1000, 0.6, 0.2), ("new", 0, 0, 1000, 0.8, 0.1), ("open", 0, 0, 1000, 0.0, 0.3)])
    a["vv_mean_db"], b["vv_mean_db"] = [-6.0, -14.0, -15.0], [-3.0, -5.0, -12.0]
    m = confirm(compare(a, b)).set_index("cell_id")
    assert m.loc["dense", "densified"]
    assert not m.loc["new", "densified"] and not m.loc["open", "densified"]
    assert summarize(m.reset_index())["confirmed"]["densified"] == 1
