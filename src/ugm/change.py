"""Cell-by-cell change between two monthly H3 tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ugm.config import City
from ugm.stats import hex_polygons

PIXEL_KM2 = 1e-4  # 10 m pixel


def compare(a: pd.DataFrame, b: pd.DataFrame, min_fill: float = 0.5) -> pd.DataFrame:
    """Join two tables on cell_id and add share deltas.

    Cells with fewer valid pixels than min_fill times the median in either month are dropped.
    """
    full = min_fill * max(a["n_valid"].median(), b["n_valid"].median())
    a = a[a["n_valid"] >= full]
    b = b[b["n_valid"] >= full]
    m = a[["cell_id", "lat", "lon", "n_valid", "builtup_share", "ndvi_mean"]].merge(
        b[["cell_id", "n_valid", "builtup_share", "ndvi_mean"]],
        on="cell_id",
        suffixes=("_a", "_b"),
    )
    m["builtup_delta"] = (m["builtup_share_b"] - m["builtup_share_a"]).astype("float32")
    m["ndvi_delta"] = (m["ndvi_mean_b"] - m["ndvi_mean_a"]).astype("float32")
    m["builtup_km2_delta"] = (
        m["builtup_delta"] * m[["n_valid_a", "n_valid_b"]].mean(axis=1) * PIXEL_KM2
    ).astype("float32")
    return m


def summarize(df: pd.DataFrame, threshold: float = 0.2) -> dict:
    d = df["builtup_delta"]
    q = d.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "cells": int(len(df)),
        "net_builtup_km2": float(df["builtup_km2_delta"].sum()),
        "mean_delta": float(d.mean()),
        "percentiles": {f"p{int(k * 100)}": float(v) for k, v in q.items()},
        "gained": int((d > threshold).sum()),
        "lost": int((d < -threshold).sum()),
        "threshold": threshold,
    }


def change(
    city: City,
    month_a: str,
    month_b: str,
    out_root: Path,
    res: int = 9,
    threshold: float = 0.2,
) -> tuple[pd.DataFrame, dict, Path]:
    base = out_root / city.key
    a = pd.read_parquet(base / month_a / f"h3_r{res}.parquet")
    b = pd.read_parquet(base / month_b / f"h3_r{res}.parquet")
    df = compare(a, b)
    summary = summarize(df, threshold)
    stem = base / f"change_{month_a}_{month_b}_r{res}"
    df.to_parquet(stem.with_suffix(".parquet"), compression="zstd", index=False)
    hex_polygons(df).to_file(stem.with_suffix(".gpkg"), driver="GPKG")
    return df, summary, stem
