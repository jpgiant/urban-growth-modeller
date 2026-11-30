"""Command line entry point."""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import dask
from dask.diagnostics import ProgressBar
from rasterio.errors import NotGeoreferencedWarning

from ugm.composite import median_composite
from ugm.config import ROOT, get_city, load_settings
from ugm.indices import compute_indices
from ugm.io_cog import indices_int16, rgb_uint8, write_cog
from ugm.load import load_s2, to_reflectance
from ugm.mask import apply_scl_mask
from ugm.search import search_s2

warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


def run(city_key: str, month: str, out_root: Path) -> Path:
    t0 = time.time()
    city = get_city(city_key)
    settings = load_settings()
    bands = settings["s2"]["bands"]

    items = search_s2(city_key, month)
    if not items:
        raise SystemExit(f"no Sentinel-2 scenes for {city_key} {month}")

    ds = load_s2(items, city, bands)
    print(f"{len(items)} scenes -> {ds.sizes['time']} dates, grid {ds.sizes['y']} x {ds.sizes['x']}")

    ds = to_reflectance(ds, items)
    ds = apply_scl_mask(ds, settings["s2"]["scl_mask_classes"])
    comp, valid = median_composite(ds)

    with ProgressBar():
        comp, valid = dask.compute(comp, valid)
    valid = float(valid)

    idx = compute_indices(comp)
    print(
        f"valid pixels {valid:.1%}, red median {float(comp['red'].median()):.3f}, "
        f"NDVI median {float(idx['ndvi'].median()):.2f}"
    )

    out_dir = out_root / city_key / month
    write_cog(rgb_uint8(comp, city.epsg), out_dir / "s2_rgb.tif")
    write_cog(indices_int16(idx, city.epsg), out_dir / "indices.tif", resampling="nearest")
    print(f"wrote {out_dir} in {time.time() - t0:.0f} s")
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(prog="ugm")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Monthly Sentinel-2 composite and indices for one city")
    r.add_argument("--city", required=True)
    r.add_argument("--month", required=True, help="YYYY-MM")
    r.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    a = p.parse_args()
    if a.cmd == "run":
        run(a.city, a.month, a.out)


if __name__ == "__main__":
    main()
