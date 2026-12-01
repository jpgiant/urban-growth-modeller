"""Radar level comparison between two months over cells that did not change class."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["cell_id", "n_valid", "builtup_share"]


def invariant_offsets(
    a: pd.DataFrame,
    b: pd.DataFrame,
    var: str = "vv_mean_db",
    built: float = 0.9,
    open_: float = 0.05,
    min_fill: float = 0.5,
) -> pd.DataFrame:
    """Median of var in month a and b, and the paired difference b - a, per group of stable cells."""
    cols = COLUMNS + [var]
    m = a[cols].merge(b[cols], on="cell_id", suffixes=("_a", "_b"))
    full = (m["n_valid_a"] >= min_fill * a["n_valid"].median()) & (
        m["n_valid_b"] >= min_fill * b["n_valid"].median()
    )
    m = m[full].dropna(subset=[f"{var}_a", f"{var}_b"])
    groups = {
        "built-up in both": (m["builtup_share_a"] > built) & (m["builtup_share_b"] > built),
        "open in both": (m["builtup_share_a"] < open_) & (m["builtup_share_b"] < open_),
        "all cells": pd.Series(True, index=m.index),
    }
    rows = []
    for name, sel in groups.items():
        g = m[sel]
        rows.append(
            {
                "group": name,
                "cells": int(len(g)),
                "a": float(g[f"{var}_a"].median()) if len(g) else float("nan"),
                "b": float(g[f"{var}_b"].median()) if len(g) else float("nan"),
                "diff": float((g[f"{var}_b"] - g[f"{var}_a"]).median()) if len(g) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def radar_check(
    city_key: str, month_a: str, month_b: str, out_root: Path, var: str = "vv_mean_db", res: int = 9
) -> pd.DataFrame:
    base = Path(out_root) / city_key
    tables = []
    for month in (month_a, month_b):
        f = base / month / f"h3_r{res}.parquet"
        if not f.exists():
            raise SystemExit(f"missing {f}")
        tables.append(pd.read_parquet(f, columns=COLUMNS + [var]))
    return invariant_offsets(*tables, var=var)
