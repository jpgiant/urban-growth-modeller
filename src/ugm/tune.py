"""Threshold sweep for the built-up mask against ESA WorldCover."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from ugm.config import City, load_settings
from ugm.io_cog import read_backscatter, read_indices
from ugm.validate import BUILTUP_CLASS, confusion, load_worldcover

GRID = {
    "ndvi_max": [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
    "ndbi_min": [-0.40, -0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0],
    "vv_min_db": [-np.inf, -13.0, -12.0, -11.0, -10.0, -9.0, -8.0, -7.0],
}


def block_split(shape: tuple[int, int], block: int = 256) -> np.ndarray:
    """Checkerboard of square blocks; True marks the tuning half."""
    rows = np.arange(shape[0])[:, None] // block
    cols = np.arange(shape[1])[None, :] // block
    return (rows + cols) % 2 == 0


def f1_counts(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    tp = np.count_nonzero(pred & ref)
    fp = np.count_nonzero(pred & ~ref)
    fn = np.count_nonzero(~pred & ref)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return f1, precision, recall


def sweep(
    ndvi: np.ndarray,
    ndbi: np.ndarray,
    mndwi: np.ndarray,
    vv: np.ndarray,
    ref: np.ndarray,
    mndwi_max: float,
    grid: dict | None = None,
) -> list[dict]:
    """Score every threshold combination on flat arrays; best F1 first.

    Missing radar (NaN) never vetoes a pixel.
    """
    grid = grid or GRID
    land = mndwi < mndwi_max
    vv = np.where(np.isnan(vv), np.inf, vv)
    results = []
    for ndvi_max, ndbi_min in itertools.product(grid["ndvi_max"], grid["ndbi_min"]):
        optical = land & (ndvi < ndvi_max) & (ndbi > ndbi_min)
        for vv_min in grid["vv_min_db"]:
            f1, precision, recall = f1_counts(optical & (vv > vv_min), ref)
            results.append(
                {
                    "ndvi_max": ndvi_max,
                    "ndbi_min": ndbi_min,
                    "vv_min_db": None if np.isinf(vv_min) else vv_min,
                    "f1": f1,
                    "precision": precision,
                    "recall": recall,
                }
            )
    return sorted(results, key=lambda r: r["f1"], reverse=True)


def _score(arrays: dict, ref: np.ndarray, sel: np.ndarray, params: dict) -> dict:
    vv_min = params["vv_min_db"]
    vv = np.where(np.isnan(arrays["vv"][sel]), np.inf, arrays["vv"][sel])
    pred = (
        (arrays["mndwi"][sel] < params["mndwi_max"])
        & (arrays["ndvi"][sel] < params["ndvi_max"])
        & (arrays["ndbi"][sel] > params["ndbi_min"])
        & (vv > (-np.inf if vv_min is None else vv_min))
    )
    return confusion(pred, ref[sel], np.ones(pred.shape, dtype=bool))


def tune(city: City, month: str, out_root: Path, docs_dir: Path) -> dict:
    year = int(month[:4])
    if year not in (2020, 2021):
        raise SystemExit("WorldCover covers 2020 and 2021; use a month in one of those years")
    base = load_settings()["builtup"]
    src = out_root / city.key / month
    idx = read_indices(src / "indices.tif")
    s1 = read_backscatter(src / "s1_vv_vh.tif")
    ref = load_worldcover(city, year).values == BUILTUP_CLASS
    if idx["ndvi"].shape != ref.shape or s1["vv"].shape != ref.shape:
        raise SystemExit("grid mismatch between indices, radar and WorldCover")

    arrays = {k: idx[k].values for k in ("ndvi", "ndbi", "mndwi")}
    arrays["vv"] = s1["vv"].values
    valid = ~np.isnan(arrays["ndvi"]) & ~np.isnan(arrays["ndbi"]) & ~np.isnan(arrays["mndwi"])
    half = block_split(ref.shape)
    tune_sel = valid & half
    test_sel = valid & ~half

    ranked = sweep(
        *(arrays[k][tune_sel] for k in ("ndvi", "ndbi", "mndwi", "vv")),
        ref[tune_sel],
        base["mndwi_max"],
    )
    best = {**ranked[0], "mndwi_max": base["mndwi_max"]}
    current = {**base, "vv_min_db": base["vv_min_db"]}

    result = {
        "city": city.key,
        "month": month,
        "reference": f"ESA WorldCover {year}",
        "top": ranked[:10],
        "best": best,
        "current": {k: current[k] for k in ("ndvi_max", "ndbi_min", "mndwi_max", "vv_min_db")},
        "scores": {
            name: {
                "tuning_half": _score(arrays, ref, tune_sel, params),
                "test_half": _score(arrays, ref, test_sel, params),
            }
            for name, params in (("current", result_params(current)), ("best", result_params(best)))
        },
    }
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / f"tune_{city.key}_{month}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def result_params(p: dict) -> dict:
    return {k: p[k] for k in ("ndvi_max", "ndbi_min", "mndwi_max", "vv_min_db")}
