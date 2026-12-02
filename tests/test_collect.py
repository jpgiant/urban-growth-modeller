import pandas as pd

from ugm.collect import stack


def cells(ids, share):
    return pd.DataFrame({"cell_id": ids, "n_valid": [950] * len(ids), "builtup_share": [share] * len(ids)})


def test_stack_adds_month_and_quality():
    tables = {"2025-01": cells(["b", "a"], 0.4), "2021-01": cells(["a", "b"], 0.3)}
    quality = pd.DataFrame({"month": ["2021-01", "2025-01"], "valid_pct": [100.0, 70.0], "usable": [True, False]})
    df = stack(tables, quality)
    assert list(df["month"]) == ["2021-01", "2021-01", "2025-01", "2025-01"]
    assert list(df["cell_id"]) == ["a", "b", "a", "b"]
    assert df.loc[df["month"] == "2025-01", "month_usable"].eq(False).all()
    assert df.loc[df["month"] == "2021-01", "month_valid_pct"].eq(100.0).all()
