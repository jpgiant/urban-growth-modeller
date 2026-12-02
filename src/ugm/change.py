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
    extra = [c for c in ("vv_mean_db", "ndbi_mean") if c in a and c in b]
    m = a[["cell_id", "lat", "lon", "n_valid", "builtup_share", "ndvi_mean", *extra]].merge(
        b[["cell_id", "n_valid", "builtup_share", "ndvi_mean", *extra]],
        on="cell_id",
        suffixes=("_a", "_b"),
    )
    m["builtup_delta"] = (m["builtup_share_b"] - m["builtup_share_a"]).astype("float32")
    m["ndvi_delta"] = (m["ndvi_mean_b"] - m["ndvi_mean_a"]).astype("float32")
    if "vv_mean_db" in extra:
        m["vv_delta_db"] = (m["vv_mean_db_b"] - m["vv_mean_db_a"]).astype("float32")
    if "ndbi_mean" in extra:
        m["ndbi_delta"] = (m["ndbi_mean_b"] - m["ndbi_mean_a"]).astype("float32")
    m["builtup_km2_delta"] = (
        m["builtup_delta"] * m[["n_valid_a", "n_valid_b"]].mean(axis=1) * PIXEL_KM2
    ).astype("float32")
    return m


def confirm(
    df: pd.DataFrame, vv_db: float = 1.0, ndbi_loss: float = 0.05, dense_db: float = 2.0, built_min: float = 0.3
) -> pd.DataFrame:
    """Mark share changes backed by other evidence.

    Gains need a VV rise of at least vv_db. Losses need a VV fall of at least vv_db and,
    when NDBI is present, an NDBI fall of at least ndbi_loss. Cells without radar are not confirmed.
    Densified: already built-up cells (share >= built_min in month a) whose VV rose by dense_db or
    more without a confirmed share gain; thinned is the same with VV falling.
    """
    d, dv = df["builtup_delta"], df["vv_delta_db"]
    loss = (d < 0) & (dv <= -vv_db)
    if "ndbi_delta" in df:
        loss &= df["ndbi_delta"] <= -ndbi_loss
    df["confirmed"] = ((d > 0) & (dv >= vv_db)) | loss
    built = df["builtup_share_a"] >= built_min
    df["densified"] = built & (dv >= dense_db) & ~(df["confirmed"] & (d > 0))
    df["thinned"] = built & (dv <= -dense_db) & ~(df["confirmed"] & (d < 0))
    df["builtup_km2_confirmed"] = df["builtup_km2_delta"].where(df["confirmed"], 0.0).astype("float32")
    return df


def summarize(df: pd.DataFrame, threshold: float = 0.2) -> dict:
    d = df["builtup_delta"]
    q = d.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    out = {
        "cells": int(len(df)),
        "net_builtup_km2": float(df["builtup_km2_delta"].sum()),
        "mean_delta": float(d.mean()),
        "percentiles": {f"p{int(k * 100)}": float(v) for k, v in q.items()},
        "gained": int((d > threshold).sum()),
        "lost": int((d < -threshold).sum()),
        "threshold": threshold,
    }
    if "confirmed" in df:
        c, k = df["confirmed"], df["builtup_km2_confirmed"]
        out["confirmed"] = {
            "net_km2": float(k.sum()),
            "gain_km2": float(k[k > 0].sum()),
            "loss_km2": float(k[k < 0].sum()),
            "gained": int((c & (d > threshold)).sum()),
            "lost": int((c & (d < -threshold)).sum()),
            "densified": int(df["densified"].sum()),
            "thinned": int(df["thinned"].sum()),
        }
    return out


def change(
    city: City,
    month_a: str,
    month_b: str,
    out_root: Path,
    res: int = 9,
    threshold: float = 0.2,
    confirm_vv: float | None = 1.0,
    confirm_ndbi: float = 0.05,
) -> tuple[pd.DataFrame, dict, Path]:
    base = out_root / city.key
    a = pd.read_parquet(base / month_a / f"h3_r{res}.parquet")
    b = pd.read_parquet(base / month_b / f"h3_r{res}.parquet")
    df = compare(a, b)
    if confirm_vv is not None and "vv_delta_db" in df:
        df = confirm(df, confirm_vv, confirm_ndbi)
    summary = summarize(df, threshold)
    stem = base / f"change_{month_a}_{month_b}_r{res}"
    df.to_parquet(stem.with_suffix(".parquet"), compression="zstd", index=False)
    hex_polygons(df).to_file(stem.with_suffix(".gpkg"), driver="GPKG")
    return df, summary, stem


def window_table(base: Path, months: list[str], res: int = 9) -> tuple[pd.DataFrame, list[str]]:
    """Per-cell median over a window of months; cells seen in most of the months only."""
    cols = ["cell_id", "lat", "lon", "n_valid", "builtup_share", "ndvi_mean", "vv_mean_db", "ndbi_mean"]
    frames, used = [], []
    for m in months:
        f = base / m / f"h3_r{res}.parquet"
        if f.exists():
            t = pd.read_parquet(f)
            frames.append(t[[c for c in cols if c in t]])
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
        **{c: (c, "median") for c in ("vv_mean_db", "ndbi_mean") if all(c in f for f in frames)},
        n_months=("builtup_share", "size"),
    ).reset_index()
    out = out[out["n_months"] > len(frames) / 2].copy()
    for c in ("builtup_share", "ndvi_mean", "vv_mean_db", "ndbi_mean"):
        if c in out:
            out[c] = out[c].astype("float32")
    return out, used


def change_windows(
    city: City,
    months_a: list[str],
    months_b: list[str],
    out_root: Path,
    res: int = 9,
    threshold: float = 0.2,
    confirm_vv: float | None = 1.0,
    confirm_ndbi: float = 0.05,
) -> tuple[pd.DataFrame, dict, Path]:
    base = out_root / city.key
    a, used_a = window_table(base, months_a, res)
    b, used_b = window_table(base, months_b, res)
    df = compare(a, b)
    if confirm_vv is not None and "vv_delta_db" in df:
        df = confirm(df, confirm_vv, confirm_ndbi)
    summary = summarize(df, threshold)
    summary["months_a"], summary["months_b"] = used_a, used_b
    stem = base / f"change_w{used_a[0]}to{used_a[-1]}_w{used_b[0]}to{used_b[-1]}_r{res}"
    df.to_parquet(stem.with_suffix(".parquet"), compression="zstd", index=False)
    hex_polygons(df).to_file(stem.with_suffix(".gpkg"), driver="GPKG")
    return df, summary, stem
