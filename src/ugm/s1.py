"""Sentinel-1 RTC backscatter from Planetary Computer."""

from __future__ import annotations

import numpy as np
import odc.stac
import planetary_computer
import xarray as xr
from pystac_client import Client

from ugm.config import City, load_settings
from ugm.load import city_geobox
from ugm.search import month_range


def search_s1(city: City, month: str) -> list:
    s = load_settings()["stac"]
    client = Client.open(s["planetary_computer"], modifier=planetary_computer.sign_inplace)
    search = client.search(
        collections=[s["s1_collection"]],
        bbox=city.bbox,
        datetime=month_range(month),
    )
    return list(search.items())


def load_s1(items: list, city: City, chunk: int = 1024) -> xr.Dataset:
    """Lazy VV and VH cube (linear power) on the city grid."""
    return odc.stac.load(
        items,
        bands=["vv", "vh"],
        geobox=city_geobox(city),
        groupby="solar_day",
        resampling="bilinear",
        chunks={"x": chunk, "y": chunk},
    )


def to_db(ds: xr.Dataset) -> xr.Dataset:
    """Linear power to dB; non-positive values become NaN."""
    return (10 * np.log10(ds.where(ds > 0))).astype("float32")


def mean_db(ds: xr.Dataset) -> xr.Dataset:
    return ds.chunk({"time": -1}).mean(dim="time", skipna=True)


def scene_table(items: list) -> list[dict]:
    """Acquisition details of Sentinel-1 items, oldest first."""
    rows = []
    for it in sorted(items, key=lambda i: i.datetime):
        p = it.properties
        rows.append(
            {
                "date": f"{it.datetime:%Y-%m-%d %H:%M}",
                "platform": str(p.get("platform", "")).upper().replace("SENTINEL-1", "S1"),
                "orbit": p.get("sat:orbit_state", ""),
                "rel_orbit": p.get("sat:relative_orbit", ""),
                "mode": p.get("sar:instrument_mode", ""),
            }
        )
    return rows
