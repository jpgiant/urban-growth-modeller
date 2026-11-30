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
