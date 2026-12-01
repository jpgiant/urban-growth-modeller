import numpy as np
import pandas as pd

from ugm.audit import flag_months, month_row


def cells(share, n=100, nv=950, vv=-9.0):
    return pd.DataFrame(
        {
            "n_valid": np.full(n, nv),
            "builtup_share": np.full(n, share),
            "ndvi_mean": np.full(n, 0.3),
            "vv_mean_db": np.full(n, vv),
        }
    )


def test_month_row_weights_by_pixels():
    df = pd.DataFrame(
        {"n_valid": [900, 100], "builtup_share": [0.2, 1.0], "ndvi_mean": [0.3, 0.1], "vv_mean_db": [-9.0, np.nan]}
    )
    r = month_row("2024-01", df)
    assert r["cells"] == 2 and r["pixels"] == 1000
    assert abs(r["builtup_share"] - 0.28) < 1e-9
    assert r["no_radar"] == 0.5


def test_flags_jump_and_missing_radar():
    rows = [
        month_row("2024-01", cells(0.16)),
        month_row("2024-02", cells(0.17)),
        month_row("2024-03", cells(0.25)),
        month_row("2024-04", cells(0.25, vv=np.nan)),
    ]
    t = flag_months(pd.DataFrame(rows))
    flags = dict(zip(t["month"], t["flags"]))
    assert flags["2024-01"] == "" and flags["2024-02"] == ""
    assert "share jump" in flags["2024-03"]
    assert "no radar" in flags["2024-04"]


def test_flags_radar_level_drift():
    rows = [month_row(f"2024-0{i}", cells(0.2, vv=-9.0)) for i in (1, 2, 3)]
    rows.append(month_row("2024-04", cells(0.2, vv=-12.5)))
    t = flag_months(pd.DataFrame(rows))
    flags = dict(zip(t["month"], t["flags"]))
    assert flags["2024-02"] == ""
    assert "radar level" in flags["2024-04"]
