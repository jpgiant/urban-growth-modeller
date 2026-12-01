"""Per-month quality table built from the monthly H3 statistics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["n_valid", "builtup_share", "ndvi_mean", "vv_mean_db"]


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
        "vv_median_db": float(df["vv_mean_db"].median()),
    }


def flag_months(
    table: pd.DataFrame, jump: float = 0.03, fill: float = 0.98, radar: float = 0.05, drift: float = 1.5
) -> pd.DataFrame:
    """Add a flags column: short coverage, missing radar, radar level off the series median, or a large step."""
    t = table.sort_values("month").reset_index(drop=True)
    step = t["builtup_share"].diff().abs()
    vv_ref = t["vv_median_db"].median()
    flags = []
    for i, r in t.iterrows():
        f = []
        if r["pixels"] < fill * t["pixels"].median():
            f.append("few pixels")
        if r["cells"] < fill * t["cells"].median():
            f.append("few cells")
        if r["no_radar"] > radar:
            f.append("no radar")
        if abs(r["vv_median_db"] - vv_ref) > drift:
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
            rows.append(month_row(d.name, pd.read_parquet(f, columns=COLUMNS)))
    if not rows:
        raise SystemExit(f"no H3 tables found under {base}")
    return flag_months(pd.DataFrame(rows), jump)
