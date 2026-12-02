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


def mixed(vv_open, vv_built=-4.0):
    return pd.DataFrame(
        {
            "n_valid": [950, 950],
            "builtup_share": [0.0, 1.0],
            "ndvi_mean": [0.3, 0.1],
            "vv_mean_db": [vv_open, vv_built],
        }
    )


def test_flags_radar_level_drift():
    rows = [month_row(f"2024-0{i}", mixed(-15.0)) for i in (1, 2, 3)]
    rows.append(month_row("2024-04", mixed(-17.0)))
    t = flag_months(pd.DataFrame(rows))
    flags = dict(zip(t["month"], t["flags"]))
    assert flags["2024-02"] == ""
    assert "radar level" in flags["2024-04"]


def test_composition_change_is_not_radar_drift():
    rows = [month_row(f"2024-0{i}", cells(0.2)) for i in (1, 2, 3)]
    t = flag_months(pd.DataFrame(rows))
    assert not any("radar level" in f for f in t["flags"])


def test_step_only_between_consecutive_months():
    rows = [month_row("2021-01", cells(0.30)), month_row("2024-11", cells(0.40)), month_row("2024-12", cells(0.41))]
    t = flag_months(pd.DataFrame(rows))
    assert not any("share jump" in f for f in t["flags"])


def test_month_under_80_percent_is_not_usable():
    rows = [month_row("2024-06", cells(0.3)), month_row("2024-07", cells(0.3, nv=700)), month_row("2024-08", cells(0.3))]
    t = flag_months(pd.DataFrame(rows)).set_index("month")
    assert t.loc["2024-06", "usable"] and t.loc["2024-08", "usable"]
    assert not t.loc["2024-07", "usable"]
    assert abs(t.loc["2024-07", "valid_pct"] - 100 * 700 / 950) < 1e-6
    assert "under 80% valid" in t.loc["2024-07", "flags"]


def test_open_group_ignores_water_cells():
    df = pd.DataFrame(
        {
            "n_valid": [950, 950, 950],
            "n_land": [0, 950, 950],
            "builtup_share": [0.0, 0.0, 1.0],
            "ndvi_mean": [-0.2, 0.4, 0.1],
            "vv_mean_db": [-22.0, -14.0, -4.0],
        }
    )
    assert month_row("2024-01", df)["vv_open_db"] == -14.0
    assert month_row("2024-01", df.drop(columns="n_land"))["vv_open_db"] == -18.0
