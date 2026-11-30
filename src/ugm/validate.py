"""Built-up mask validation against ESA WorldCover."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import odc.stac
import planetary_computer
import rioxarray
import xarray as xr
from pystac_client import Client

from ugm.builtup import NODATA
from ugm.config import City, load_settings
from ugm.load import city_geobox

BUILTUP_CLASS = 50


def load_worldcover(city: City, year: int, chunk: int = 1024) -> xr.DataArray:
    s = load_settings()["stac"]
    client = Client.open(s["planetary_computer"], modifier=planetary_computer.sign_inplace)
    items = list(
        client.search(
            collections=[s["worldcover_collection"]],
            bbox=city.bbox,
            datetime=f"{year}-01-01/{year}-12-31",
        ).items()
    )
    if not items:
        raise SystemExit(f"no WorldCover items for {year}")
    ds = odc.stac.load(
        items,
        bands=["map"],
        geobox=city_geobox(city),
        resampling="nearest",
        chunks={"x": chunk, "y": chunk},
    )
    return ds["map"].isel(time=0, drop=True).compute()


def confusion(pred: np.ndarray, ref: np.ndarray, valid: np.ndarray) -> dict:
    """Counts and scores for the built-up class over the valid pixels."""
    p = pred[valid].astype(bool)
    r = ref[valid].astype(bool)
    tp = int((p & r).sum())
    fp = int((p & ~r).sum())
    fn = int((~p & r).sum())
    tn = int((~p & ~r).sum())
    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pixels": n,
        "overall_accuracy": (tp + tn) / n if n else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "reference_builtup_share": (tp + fn) / n if n else 0.0,
        "predicted_builtup_share": (tp + fp) / n if n else 0.0,
    }


def validate(city: City, month: str, out_root: Path, docs_dir: Path) -> dict:
    year = int(month[:4])
    if year not in (2020, 2021):
        raise SystemExit("WorldCover covers 2020 and 2021; use a month in one of those years")
    mask_path = out_root / city.key / month / "builtup.tif"
    mask = rioxarray.open_rasterio(mask_path).isel(band=0, drop=True).values
    wc = load_worldcover(city, year).values
    if mask.shape != wc.shape:
        raise SystemExit(f"grid mismatch: mask {mask.shape}, WorldCover {wc.shape}")
    result = confusion(mask == 1, wc == BUILTUP_CLASS, mask != NODATA)
    result.update({"city": city.key, "month": month, "reference": f"ESA WorldCover {year}"})
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / f"validation_{city.key}_{month}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
