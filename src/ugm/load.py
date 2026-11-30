"""Sentinel-2 L2A loading onto the city grid."""

from __future__ import annotations

import math

import odc.stac
import xarray as xr
from odc.geo.geobox import GeoBox
from pyproj import Transformer

from ugm.config import City

odc.stac.configure_rio(cloud_defaults=True)


def city_geobox(city: City) -> GeoBox:
    """Pixel grid in the city's UTM zone, snapped to the resolution."""
    t = Transformer.from_crs(4326, city.epsg, always_xy=True)
    lon0, lat0, lon1, lat1 = city.bbox
    xs, ys = t.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    r = city.resolution
    x0, y0 = math.floor(min(xs) / r) * r, math.floor(min(ys) / r) * r
    x1, y1 = math.ceil(max(xs) / r) * r, math.ceil(max(ys) / r) * r
    return GeoBox.from_bbox((x0, y0, x1, y1), crs=f"EPSG:{city.epsg}", resolution=r)


def load_s2(items: list, city: City, bands: list[str], chunk: int = 1024) -> xr.Dataset:
    """Lazy cube (time, y, x), one time step per acquisition day."""
    return odc.stac.load(
        items,
        bands=bands,
        geobox=city_geobox(city),
        groupby="solar_day",
        resampling={"*": "bilinear", "scl": "nearest"},
        chunks={"x": chunk, "y": chunk},
    )


def _scale_offset(items: list, band: str) -> tuple[float, float]:
    pairs = set()
    for it in items:
        rb = it.assets[band].extra_fields.get("raster:bands", [{}])[0]
        pairs.add((rb.get("scale", 1e-4), rb.get("offset", 0.0)))
    if len(pairs) != 1:
        raise ValueError(f"inconsistent scale/offset for {band}: {sorted(pairs)}")
    return pairs.pop()


def to_reflectance(ds: xr.Dataset, items: list, scl: str = "scl") -> xr.Dataset:
    """DN to surface reflectance (float32) using raster:bands scale/offset; 0 = nodata."""
    out = {}
    for b in ds.data_vars:
        if b == scl:
            out[b] = ds[b]
            continue
        scale, offset = _scale_offset(items, b)
        out[b] = (ds[b].where(ds[b] != 0) * scale + offset).astype("float32")
    return xr.Dataset(out, attrs=ds.attrs)
