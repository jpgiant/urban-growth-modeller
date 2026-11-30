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


def window_table(base: Path, months: list[str], res: int = 9) -> tuple[pd.DataFrame, list[str]]:
    """Per-cell median over a window of months; cells seen in most of the months only."""
    cols = ["cell_id", "lat", "lon", "n_valid", "builtup_share", "ndvi_mean"]
    frames, used = [], []
    for m in months:
        f = base / m / f"h3_r{res}.parquet"
        if f.exists():
            frames.append(pd.read_parquet(f, columns=cols))
            used.append(m)
    if len(frames) < 3:
        raise SystemExit(f"need at least 3 monthly tables in the window, found {len(frames)}")
    g = pd.concat(frames).groupby("cell_id")
    out = g.agg(
        lat=("lat", "first"),
        lon=("lon", "first"),
        n_valid=("n_valid", "median"),
        builtup_share=("builtup_share", "median"),
        ndvi_mean=("ndvi_mean", "median"),
        n_months=("builtup_share", "size"),
    ).reset_index()
    out = out[out["n_months"] > len(frames) / 2].copy()
    for c in ("builtup_share", "ndvi_mean"):
        out[c] = out[c].astype("float32")
    return out, used


def change_windows(
    city: City,
    months_a: list[str],
    months_b: list[str],
    out_root: Path,
    res: int = 9,
    threshold: float = 0.2,
) -> tuple[pd.DataFrame, dict, Path]:
    base = out_root / city.key
    a, used_a = window_table(base, months_a, res)
    b, used_b = window_table(base, months_b, res)
    df = compare(a, b)
    summary = summarize(df, threshold)
    summary["months_a"], summary["months_b"] = used_a, used_b
    stem = base / f"change_w{used_a[0]}to{used_a[-1]}_w{used_b[0]}to{used_b[-1]}_r{res}"
    df.to_parquet(stem.with_suffix(".parquet"), compression="zstd", index=False)
    hex_polygons(df).to_file(stem.with_suffix(".gpkg"), driver="GPKG")
    return df, summary, stem
