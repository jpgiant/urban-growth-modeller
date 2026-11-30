"""Command line entry point."""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import dask
from dask.diagnostics import ProgressBar
from rasterio.errors import NotGeoreferencedWarning

from ugm.builtup import builtup_mask
from ugm.change import change
from ugm.composite import median_composite
from ugm.config import ROOT, get_city, load_settings
from ugm.indices import compute_indices
from ugm.io_cog import (
    builtup_raster,
    indices_int16,
    load_composite,
    rgb_uint8,
    s1_raster,
    save_composite,
    write_cog,
)
from ugm.load import load_s2, to_reflectance
from ugm.mask import apply_scl_mask
from ugm.s1 import load_s1, mean_db, search_s1, to_db
from ugm.search import search_s2
from ugm.stats import stats
from ugm.tune import tune
from ugm.validate import validate

warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


def s2_composite(city, month: str, settings: dict, cache: Path, refresh: bool):
    """Monthly Sentinel-2 composite and its valid-pixel share; read from cache when present."""
    if cache.exists() and not refresh:
        print(f"using cached composite {cache}")
        comp = load_composite(cache)
        return comp, float(comp["red"].notnull().mean())

    items = search_s2(city.key, month)
    if not items:
        raise SystemExit(f"no Sentinel-2 scenes for {city.key} {month}")
    ds = load_s2(items, city, settings["s2"]["bands"])
    print(f"{len(items)} scenes -> {ds.sizes['time']} dates, grid {ds.sizes['y']} x {ds.sizes['x']}")

    ds = to_reflectance(ds, items)
    ds = apply_scl_mask(ds, settings["s2"]["scl_mask_classes"])
    comp, valid = median_composite(ds)
    with ProgressBar():
        comp, valid = dask.compute(comp, valid)
    save_composite(comp, cache, city.epsg)
    return comp, float(valid)


def s1_backscatter(city, month: str):
    items = search_s1(city, month)
    if not items:
        print(f"no Sentinel-1 scenes for {city.key} {month}")
        return None
    print(f"{len(items)} Sentinel-1 scenes")
    db = mean_db(to_db(load_s1(items, city)))
    with ProgressBar():
        return db.compute()


def run(city_key: str, month: str, out_root: Path, refresh: bool = False) -> Path:
    t0 = time.time()
    city = get_city(city_key)
    settings = load_settings()
    out_dir = out_root / city_key / month
    cache = ROOT / "data" / "cache" / city_key / month / "s2_composite.tif"

    comp, valid = s2_composite(city, month, settings, cache, refresh)
    idx = compute_indices(comp)
    print(
        f"valid pixels {valid:.1%}, red median {float(comp['red'].median()):.3f}, "
        f"NDVI median {float(idx['ndvi'].median()):.2f}"
    )
    write_cog(rgb_uint8(comp, city.epsg), out_dir / "s2_rgb.tif")
    write_cog(indices_int16(idx, city.epsg), out_dir / "indices.tif", resampling="nearest")

    s1 = s1_backscatter(city, month)
    if s1 is not None:
        print(f"VV median {float(s1['vv'].median()):.1f} dB, VH median {float(s1['vh'].median()):.1f} dB")
        write_cog(s1_raster(s1, city.epsg), out_dir / "s1_vv_vh.tif")

    mask = builtup_mask(idx, settings["builtup"], s1)
    share = float((mask == 1).sum() / (mask != 255).sum())
    print(f"built-up share of valid pixels {share:.1%}")
    write_cog(builtup_raster(mask, city.epsg), out_dir / "builtup.tif", resampling="nearest")

    print(f"wrote {out_dir} in {time.time() - t0:.0f} s")
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(prog="ugm")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Monthly composites and indices for one city")
    r.add_argument("--city", required=True)
    r.add_argument("--month", required=True, help="YYYY-MM")
    r.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    r.add_argument("--refresh", action="store_true", help="ignore the cached Sentinel-2 composite")
    v = sub.add_parser("validate", help="Compare the built-up mask with ESA WorldCover")
    v.add_argument("--city", required=True)
    v.add_argument("--month", required=True, help="YYYY-MM, in 2020 or 2021")
    v.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    t = sub.add_parser("tune", help="Sweep built-up thresholds against ESA WorldCover")
    t.add_argument("--city", required=True)
    t.add_argument("--month", required=True, help="YYYY-MM, in 2020 or 2021")
    t.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    h = sub.add_parser("stats", help="Per-cell H3 statistics from a city-month's rasters")
    h.add_argument("--city", required=True)
    h.add_argument("--month", required=True, help="YYYY-MM")
    h.add_argument("--res", type=int, default=9, help="H3 resolution")
    h.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    c = sub.add_parser("change", help="Cell-by-cell built-up change between two months")
    c.add_argument("--city", required=True)
    c.add_argument("--from", dest="month_a", required=True, help="earlier month, YYYY-MM")
    c.add_argument("--to", dest="month_b", required=True, help="later month, YYYY-MM")
    c.add_argument("--res", type=int, default=9, help="H3 resolution")
    c.add_argument("--threshold", type=float, default=0.2, help="share change counted as gain or loss")
    c.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    a = p.parse_args()
    if a.cmd == "run":
        run(a.city, a.month, a.out, a.refresh)
    elif a.cmd == "validate":
        res = validate(get_city(a.city), a.month, a.out, ROOT / "docs")
        print(f"{res['reference']}, {res['pixels']:,} pixels")
        print(f"overall accuracy {res['overall_accuracy']:.1%}, precision {res['precision']:.1%}, "
              f"recall {res['recall']:.1%}, F1 {res['f1']:.3f}")
        print(f"built-up share: reference {res['reference_builtup_share']:.1%}, "
              f"mask {res['predicted_builtup_share']:.1%}")
        print(f"             reference built | reference other")
        print(f"mask built   {res['tp']:>15,} | {res['fp']:>15,}")
        print(f"mask other   {res['fn']:>15,} | {res['tn']:>15,}")
    elif a.cmd == "tune":
        res = tune(get_city(a.city), a.month, a.out, ROOT / "docs")
        print(f"{res['reference']}; best 10 on the tuning half (F1, precision, recall)")
        for r in res["top"]:
            vv = "off" if r["vv_min_db"] is None else f"{r['vv_min_db']:g}"
            print(f"  ndvi_max {r['ndvi_max']:.2f}  ndbi_min {r['ndbi_min']:+.2f}  vv_min_db {vv:>4}"
                  f"  ->  {r['f1']:.3f}  {r['precision']:.3f}  {r['recall']:.3f}")
        for name in ("current", "best"):
            sc = res["scores"][name]
            print(f"{name:8} tuning half F1 {sc['tuning_half']['f1']:.3f}, "
                  f"test half F1 {sc['test_half']['f1']:.3f} "
                  f"(precision {sc['test_half']['precision']:.3f}, recall {sc['test_half']['recall']:.3f})")
    elif a.cmd == "stats":
        t0 = time.time()
        df, path = stats(get_city(a.city), a.month, a.out, a.res)
        full = df["n_valid"] >= 0.5 * df["n_valid"].median()
        weighted = float((df["builtup_share"] * df["n_valid"]).sum() / df["n_valid"].sum())
        print(f"{len(df):,} cells at H3 resolution {a.res} ({int(full.sum()):,} with at least half the median pixel count)")
        print(f"pixels per cell: min {df['n_valid'].min()}, median {int(df['n_valid'].median())}, "
              f"max {df['n_valid'].max()}")
        print(f"built-up share over all pixels {weighted:.1%}")
        print(f"densest cells:\n{df.nlargest(5, 'builtup_share')[['cell_id', 'builtup_share', 'n_valid']].to_string(index=False)}")
        print(f"wrote {path} and {path.with_suffix('.gpkg').name} in {time.time() - t0:.0f} s")
    elif a.cmd == "change":
        df, sm, stem = change(get_city(a.city), a.month_a, a.month_b, a.out, a.res, a.threshold)
        pc = sm["percentiles"]
        print(f"{a.city} {a.month_a} -> {a.month_b}: {sm['cells']:,} cells compared")
        print(f"net built-up change {sm['net_builtup_km2']:+.1f} km2, mean cell change {sm['mean_delta']:+.3f}")
        print("cell change percentiles: " + ", ".join(f"{k} {v:+.3f}" for k, v in pc.items()))
        print(f"cells gaining more than {sm['threshold']:.0%}: {sm['gained']:,}; losing more than {sm['threshold']:.0%}: {sm['lost']:,}")
        top = df.nlargest(10, "builtup_delta")[["cell_id", "lat", "lon", "builtup_share_a", "builtup_share_b", "builtup_delta"]]
        print(f"largest gains:\n{top.to_string(index=False, float_format=lambda v: f'{v:.3f}')}")
        print(f"wrote {stem.name}.parquet and {stem.name}.gpkg in {stem.parent}")


if __name__ == "__main__":
    main()
