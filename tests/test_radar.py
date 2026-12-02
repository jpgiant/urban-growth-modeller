import numpy as np
import pandas as pd

from ugm.radar import invariant_offsets


def table(share, vv):
    n = len(share)
    return pd.DataFrame(
        {
            "cell_id": [f"c{i}" for i in range(n)],
            "n_valid": np.full(n, 950),
            "builtup_share": share,
            "vv_mean_db": vv,
        }
    )


def test_offsets_use_only_stable_cells():
    share = [1.0, 1.0, 0.0, 0.0, 0.5]
    a = table(share, [-6.0, -6.0, -14.0, -14.0, -10.0])
    b = table(share, [-5.0, -5.0, -13.0, -13.0, -4.0])
    r = invariant_offsets(a, b).set_index("group")
    assert r.loc["built-up in both", "cells"] == 2
    assert np.isclose(r.loc["built-up in both", "diff"], 1.0)
    assert np.isclose(r.loc["open in both", "diff"], 1.0)
    assert r.loc["all cells", "cells"] == 5


def test_changed_cells_are_excluded():
    a = table([0.0, 0.0], [-14.0, -14.0])
    b = table([1.0, 1.0], [-6.0, -6.0])
    r = invariant_offsets(a, b).set_index("group")
    assert r.loc["built-up in both", "cells"] == 0
    assert r.loc["open in both", "cells"] == 0


def test_other_variable():
    share = [1.0, 0.0]
    a = table(share, [-6.0, -14.0]).assign(ndvi_mean=[0.1, 0.4])
    b = table(share, [-6.0, -14.0]).assign(ndvi_mean=[0.1, 0.3])
    r = invariant_offsets(a, b, var="ndvi_mean").set_index("group")
    assert np.isclose(r.loc["open in both", "diff"], -0.1)
    assert np.isclose(r.loc["built-up in both", "diff"], 0.0)


def test_open_group_needs_land_when_counted():
    share = [0.0, 0.0]
    a = table(share, [-22.0, -14.0]).assign(n_land=[0, 950])
    b = table(share, [-18.0, -14.0]).assign(n_land=[0, 950])
    r = invariant_offsets(a, b).set_index("group")
    assert r.loc["open in both", "cells"] == 1
    assert np.isclose(r.loc["open in both", "diff"], 0.0)
