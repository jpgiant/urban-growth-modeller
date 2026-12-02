"""Per-month quality table built from the monthly H3 statistics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["n_valid", "builtup_share", "ndvi_mean", "vv_mean_db"]
OPEN, BUILT, LAND = 0.05, 0.9, 0.9


def open_land(df: pd.DataFrame, open_: float = OPEN, land: float = LAND) -> pd.Series:
    """Cells with almost no built-up pixels; when n_land is present, also mostly land (no sea or lakes)."""
    sel = df["builtup_share"] < open_
    if "n_land" in df:
        sel &= df["n_land"] >= land * df["n_valid"]
    return sel


def month_row(month: str, df: pd.DataFrame) -> dict:
    """One summary row; shares and means are weighted by valid pixels per cell."""
    w = df["n_valid"]
    total = float(w.sum())
    return {
        "month": month,
        "cells": int(len(df)),
        "pixels": int(total),
        "builtup_share": float((df["builtup_share"] * w).sum() / total),
        "ndvi_mean": float((df["ndvi_mean"] * w).sum() / total),
        "no_radar": float(df["vv_mean_db"].isna().mean()),
        "vv_open_db": float(df.loc[open_land(df), "vv_mean_db"].median()),
        "vv_built_db": float(df.loc[df["builtup_share"] > BUILT, "vv_mean_db"].median()),
    }


def flag_months(
    table: pd.DataFrame,
    jump: float = 0.03,
    fill: float = 0.98,
    radar: float = 0.05,
    drift: float = 1.5,
    min_valid: float = 0.8,
) -> pd.DataFrame:
    """Add valid_pct, usable and a flags column.

    valid_pct is the month's valid pixels as a share of the best month in the series; a month
    under min_valid is not usable. Flags: unusable, short coverage, missing radar, radar level of
    open or built-up cells off the series median, or a large step between consecutive months.
    """
    t = table.sort_values("month").reset_index(drop=True)
    t["valid_pct"] = 100.0 * t["pixels"] / t["pixels"].max()
    t["usable"] = t["valid_pct"] >= 100.0 * min_valid
    gap = pd.PeriodIndex(t["month"], freq="M").astype("int64")
    step = t["builtup_share"].diff().abs().where(pd.Series(gap).diff() == 1)
    ref = {c: t[c].median() for c in ("vv_open_db", "vv_built_db")}
    flags = []
    for i, r in t.iterrows():
        f = []
        if not r["usable"]:
            f.append(f"under {min_valid:.0%} valid")
        if r["pixels"] < fill * t["pixels"].median():
            f.append("few pixels")
        if r["cells"] < fill * t["cells"].median():
            f.append("few cells")
        if r["no_radar"] > radar:
            f.append("no radar")
        if any(abs(r[c] - ref[c]) > drift for c in ref):
            f.append("radar level")
        if step[i] > jump:
            f.append("share jump")
        flags.append(", ".join(f))
    t["flags"] = flags
    return t


def audit(city_key: str, out_root: Path, res: int = 9, jump: float = 0.03) -> pd.DataFrame:
    base = Path(out_root) / city_key
    rows = []
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        f = d / f"h3_r{res}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            rows.append(month_row(d.name, df[[c for c in COLUMNS + ["n_land"] if c in df]]))
    if not rows:
        raise SystemExit(f"no H3 tables found under {base}")
    return flag_months(pd.DataFrame(rows), jump)
