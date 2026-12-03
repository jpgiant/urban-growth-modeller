"""Command line entry point."""

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

import dask
from dask.diagnostics import ProgressBar
from rasterio.errors import NotGeoreferencedWarning

from ugm import catalog, store
from ugm.admin import admin
from ugm.audit import audit
from ugm.builtup import builtup_mask
from ugm.change import change, change_windows
from ugm.collect import collect
from ugm.composite import median_composite
from ugm.config import BUILTUP_KEYS, ROOT, builtup_params, get_city, load_cities, load_settings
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
from ugm.months import parse_window, plan_months
from ugm.radar import radar_check
from ugm.s1 import load_s1, mean_db, scene_table, search_s1, to_db
from ugm.search import search_s2
from ugm.stats import compute_stats, land_city, stats, write_stats
from ugm.tune import evaluate, tune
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


def run(
    city_key: str,
    month: str,
    out_root: Path,
    refresh: bool = False,
    lite: bool = False,
    with_stats: bool = False,
    res: int = 9,
) -> Path:
    """One city-month. Lite mode skips the RGB, index and radar rasters and the GeoPackage."""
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
    if not lite:
        write_cog(rgb_uint8(comp, city.epsg), out_dir / "s2_rgb.tif")
        write_cog(indices_int16(idx, city.epsg), out_dir / "indices.tif", resampling="nearest")

    s1 = s1_backscatter(city, month)
    if s1 is not None:
        print(f"VV median {float(s1['vv'].median()):.1f} dB, VH median {float(s1['vh'].median()):.1f} dB")
        if not lite:
            write_cog(s1_raster(s1, city.epsg), out_dir / "s1_vv_vh.tif")

    mask = builtup_mask(idx, builtup_params(city, settings), s1)
    share = float((mask == 1).sum() / (mask != 255).sum())
    print(f"built-up share of valid pixels {share:.1%}")
    write_cog(builtup_raster(mask, city.epsg), out_dir / "builtup.tif", resampling="nearest")

    if with_stats:
        df = compute_stats(city, month, mask, idx, s1, res)
        path = write_stats(df, out_dir, res, gpkg=not lite)
        print(f"{len(df):,} H3 cells written to {path.name}")

    print(f"wrote {out_dir} in {time.time() - t0:.0f} s")
    return out_dir


def print_change(title: str, df, sm: dict, stem: Path) -> None:
    pc = sm["percentiles"]
    print(f"{title}: {sm['cells']:,} cells compared")
    print(f"net built-up change {sm['net_builtup_km2']:+.1f} km2, mean cell change {sm['mean_delta']:+.3f}")
    print("cell change percentiles: " + ", ".join(f"{k} {v:+.3f}" for k, v in pc.items()))
    print(f"cells gaining more than {sm['threshold']:.0%}: {sm['gained']:,}; "
          f"losing more than {sm['threshold']:.0%}: {sm['lost']:,}")
    if "confirmed" in sm:
        c = sm["confirmed"]
        print(f"radar-confirmed: net {c['net_km2']:+.1f} km2 (gains {c['gain_km2']:+.1f}, losses {c['loss_km2']:+.1f}); "
              f"cells gaining {c['gained']:,}, losing {c['lost']:,}")
        print(f"built-up cells with VV up 2 dB or more (densified): {c['densified']:,}; down (thinned): {c['thinned']:,}")
    cols = ["cell_id", "lat", "lon", "builtup_share_a", "builtup_share_b", "builtup_delta"]
    top = df.nlargest(10, "builtup_delta")[cols]
    print("largest gains:\n" + top.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {stem.name}.parquet and {stem.name}.gpkg in {stem.parent}")


def print_model(sm: dict) -> None:
    t = sm["test"]
    print(f"{sm['city']} {sm['from']} -> {sm['to']}: {sm['candidates']:,} open pixels, "
          f"{sm['grew']:,} grew ({sm['growth_rate']:.2%})")
    print(f"held-out blocks: {t['test_blocks']}, {t['test_pixels']:,} pixels; "
          f"AUC {t['auc_full']:.3f} (distance only {t['auc_distance_only']:.3f})")
    print("odds ratio per 1 sd:")
    for o in sm["odds_ratios"]:
        print(f"  {o['driver']:<17} x{o['odds_ratio_per_sd']:.2f}  (1 sd = {o['sd']:.3g})")
    print("calibration (predicted -> observed): "
          + ", ".join(f"{c['pred']:.1%}->{c['obs']:.1%}" for c in t["calibration"]))
    print(f"expected new built-up on open land: {sm['expected_new_km2']:.1f} km2 over a similar period")
    print("wrote " + ", ".join(Path(x).name for x in sm["paths"]) + f" in {Path(sm['paths'][0]).parent}")


def main() -> None:
    p = argparse.ArgumentParser(prog="ugm")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Monthly composites and indices for one city")
    r.add_argument("--city", required=True)
    r.add_argument("--month", required=True, help="YYYY-MM")
    r.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    r.add_argument("--refresh", action="store_true", help="ignore the cached Sentinel-2 composite")
    r.add_argument("--lite", action="store_true", help="write only the mask (and stats)")
    r.add_argument("--with-stats", action="store_true", help="also write the H3 statistics")
    v = sub.add_parser("validate", help="Compare the built-up mask with ESA WorldCover")
    v.add_argument("--city", required=True)
    v.add_argument("--month", required=True, help="YYYY-MM, in 2020 or 2021")
    v.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    t = sub.add_parser("tune", help="Sweep built-up thresholds against ESA WorldCover")
    t.add_argument("--city", required=True)
    t.add_argument("--month", required=True, help="YYYY-MM, in 2020 or 2021")
    t.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    e = sub.add_parser("evaluate", help="Score a shared threshold set against each city's own, on cached rasters")
    e.add_argument("--cities", required=True, help="comma-separated city keys")
    e.add_argument("--month", required=True, help="YYYY-MM, in 2020 or 2021")
    e.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="candidate threshold, e.g. ndvi_max=0.45 (repeatable)")
    e.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    i = sub.add_parser("s1-info", help="List the Sentinel-1 scenes of one or more months (satellite, orbit)")
    i.add_argument("--city", required=True)
    i.add_argument("--months", required=True, help="comma-separated YYYY-MM")
    rc = sub.add_parser("radar-check", help="Compare a cell variable (default VV) between two months over cells that did not change class")
    rc.add_argument("--city", required=True)
    rc.add_argument("--a", required=True, help="first month, YYYY-MM")
    rc.add_argument("--b", required=True, help="second month, YYYY-MM")
    rc.add_argument("--var", default="vv_mean_db", help="H3 column to compare, e.g. ndvi_mean")
    rc.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    h = sub.add_parser("stats", help="Per-cell H3 statistics from a city-month's rasters")
    h.add_argument("--city", required=True)
    h.add_argument("--month", required=True, help="YYYY-MM")
    h.add_argument("--res", type=int, default=9, help="H3 resolution")
    h.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    cg = sub.add_parser("catalog", help="Write the STAC catalog to data/stac (needs `ugm collect` first)")
    cg.add_argument("--city", nargs="*", help="cities to include; default all")
    pb = sub.add_parser("publish", help="Write the STAC catalog and upload masks, stats and catalog to R2")
    pb.add_argument("--city", nargs="*", help="cities to include; default all")
    pb.add_argument("--dry-run", action="store_true", help="list what would be uploaded; no keys needed")
    ln = sub.add_parser("land", help="Add land-pixel counts to existing H3 tables (cached composites, no download)")
    ln.add_argument("--city", required=True)
    ln.add_argument("--res", type=int, default=9, help="H3 resolution")
    ln.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    c = sub.add_parser("change", help="Cell-by-cell built-up change between two months")
    c.add_argument("--city", required=True)
    c.add_argument("--from", dest="month_a", required=True, help="earlier month, YYYY-MM")
    c.add_argument("--to", dest="month_b", required=True, help="later month, YYYY-MM")
    c.add_argument("--res", type=int, default=9, help="H3 resolution")
    c.add_argument("--threshold", type=float, default=0.2, help="share change counted as gain or loss")
    c.add_argument("--confirm-vv", type=float, default=1.0, help="VV change in dB that confirms a gain or loss; negative disables")
    c.add_argument("--confirm-ndbi", type=float, default=0.05, help="NDBI fall also required to confirm a loss")
    c.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    b = sub.add_parser("backfill", help="Run a range of months for one city (Prefect flow)")
    b.add_argument("--city", required=True)
    b.add_argument("--from", dest="start", required=True, help="first month, YYYY-MM")
    b.add_argument("--to", dest="end", required=True, help="last month, YYYY-MM")
    b.add_argument("--all-months", action="store_true", help="include months outside dry_months")
    b.add_argument("--full", action="store_true", help="also write RGB, index and radar rasters")
    b.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    q = sub.add_parser("audit", help="Per-month quality table from the H3 statistics of one city")
    q.add_argument("--city", required=True)
    q.add_argument("--res", type=int, default=9, help="H3 resolution")
    q.add_argument("--jump", type=float, default=0.03, help="share step between months to flag")
    q.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    ad = sub.add_parser("admin", help="Monthly statistics per geoBoundaries admin unit (needs `ugm collect` first)")
    ad.add_argument("--city", required=True)
    ad.add_argument("--stats", type=Path, default=ROOT / "data" / "stats")
    ad.add_argument("--refresh", action="store_true", help="download the boundaries again")
    k = sub.add_parser("collect", help="Stack a city's monthly H3 tables into one file with month quality")
    k.add_argument("--city", required=True)
    k.add_argument("--res", type=int, default=9, help="H3 resolution")
    k.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    k.add_argument("--stats", type=Path, default=ROOT / "data" / "stats", help="writes <stats>/h3/<city>.parquet")
    w = sub.add_parser("season-change", help="Change between two windows of months (per-cell medians)")
    w.add_argument("--city", required=True)
    w.add_argument("--a", required=True, help="earlier window, YYYY-MM:YYYY-MM")
    w.add_argument("--b", required=True, help="later window, YYYY-MM:YYYY-MM")
    w.add_argument("--all-months", action="store_true", help="include months outside dry_months")
    w.add_argument("--res", type=int, default=9, help="H3 resolution")
    w.add_argument("--threshold", type=float, default=0.2, help="share change counted as gain or loss")
    w.add_argument("--confirm-vv", type=float, default=1.0, help="VV change in dB that confirms a gain or loss; negative disables")
    w.add_argument("--confirm-ndbi", type=float, default=0.05, help="NDBI fall also required to confirm a loss")
    w.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    md = sub.add_parser("model", help="Growth probability by logistic regression (open land in --from, built-up by --to)")
    md.add_argument("--city", required=True)
    md.add_argument("--from", dest="month_a", help="earlier month, YYYY-MM (default: [model] in settings.toml)")
    md.add_argument("--to", dest="month_b", help="later month, YYYY-MM (default: [model] in settings.toml)")
    md.add_argument("--samples", type=int, default=20000, help="training pixels per class")
    md.add_argument("--block-km", type=float, default=2.0, help="side of the square blocks used for the spatial test")
    md.add_argument("--test", type=float, default=0.3, help="share of blocks held out for testing")
    md.add_argument("--no-roads", action="store_true", help="leave out the OSM road driver")
    md.add_argument("--raw-label", action="store_true", help="count growth without radar-confirmed cells")
    md.add_argument("--seed", type=int, default=0)
    md.add_argument("--out", type=Path, default=ROOT / "data" / "out")
    a = p.parse_args()
    if a.cmd == "run":
        run(a.city, a.month, a.out, a.refresh, a.lite, a.with_stats)
    elif a.cmd == "backfill":
        from ugm.flow import backfill

        backfill(a.city, a.start, a.end, str(a.out), only_dry=not a.all_months, lite=not a.full)
    elif a.cmd == "audit":
        t = audit(a.city, a.out, a.res, a.jump)
        docs = ROOT / "docs"
        docs.mkdir(exist_ok=True)
        t.to_csv(docs / f"audit_{a.city}.csv", index=False)
        show = t.assign(
            builtup_share=(t["builtup_share"] * 100).round(1),
            ndvi_mean=t["ndvi_mean"].round(3),
            vv_open_db=t["vv_open_db"].round(2),
            vv_built_db=t["vv_built_db"].round(2),
            valid_pct=t["valid_pct"].round(1),
            no_radar=(t["no_radar"] * 100).round(1),
        ).rename(columns={"builtup_share": "builtup_%", "no_radar": "no_radar_%"})
        print(show.to_string(index=False))
        bad = t[t["flags"] != ""]
        print(f"{len(t)} months, {len(bad)} flagged, {int((~t['usable']).sum())} not usable; "
              f"saved docs/audit_{a.city}.csv")
    elif a.cmd == "admin":
        city = get_city(a.city)
        df, units, path = admin(city, a.stats, ROOT / "data" / "admin", a.refresh)
        print(f"{len(units)} {city.admin_level} units in the box, {df['month'].nunique()} months, {len(df):,} rows")
        share = "builtup_share_land" if "builtup_share_land" in df else "builtup_share"
        last = df[df["month"] == df["month"].max()].sort_values(share, ascending=False)
        cols = ["admin_name", "unit_km2", "coverage", "cells", "builtup_share", "builtup_share_land", "land_km2", "ndvi_mean"]
        cols = [c for c in cols if c in df]
        print(f"latest month {df['month'].max()}:\n" + last[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(f"wrote {path} and {path.stem}_units.geojson")
    elif a.cmd == "collect":
        df, path = collect(a.city, a.out, a.stats, a.res)
        months = df["month"].nunique()
        bad = sorted(df.loc[~df["month_usable"], "month"].unique())
        print(f"{len(df):,} rows, {months} months, {df['cell_id'].nunique():,} cells; not usable: {bad or 'none'}")
        print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    elif a.cmd == "validate":
        res = validate(get_city(a.city), a.month, a.out, ROOT / "docs")
        print(f"{res['reference']}, {res['pixels']:,} pixels")
        print(f"overall accuracy {res['overall_accuracy']:.1%}, precision {res['precision']:.1%}, "
              f"recall {res['recall']:.1%}, F1 {res['f1']:.3f}")
        print(f"built-up share: reference {res['reference_builtup_share']:.1%}, "
              f"mask {res['predicted_builtup_share']:.1%}")
        print("             reference built | reference other")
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
    elif a.cmd == "evaluate":
        overrides = {}
        for item in a.overrides:
            key, _, value = item.partition("=")
            if key not in BUILTUP_KEYS or not value:
                raise SystemExit(f"--set expects KEY=VALUE with KEY in {sorted(BUILTUP_KEYS)}, got {item!r}")
            overrides[key] = float(value)
        cities = [get_city(k.strip()) for k in a.cities.split(",")]
        rows = evaluate(cities, a.month, a.out, overrides)
        print(f"test half, {a.month}; candidate = global thresholds with {overrides or 'no changes'}")
        print(f"{'city':10} {'own F1':>7} {'P':>6} {'R':>6} | {'cand F1':>7} {'P':>6} {'R':>6} | {'dF1':>7}")
        for r in rows:
            c, d = r["current"], r["candidate"]
            print(f"{r['city']:10} {c['f1']:7.3f} {c['precision']:6.3f} {c['recall']:6.3f} | "
                  f"{d['f1']:7.3f} {d['precision']:6.3f} {d['recall']:6.3f} | {d['f1'] - c['f1']:+7.3f}")
        def mean(k, w):
            return sum(r[w][k] for r in rows) / len(rows)

        print(f"{'mean':10} {mean('f1', 'current'):7.3f} {'':6} {'':6} | {mean('f1', 'candidate'):7.3f}")
    elif a.cmd == "radar-check":
        t = radar_check(a.city, a.a, a.b, a.out, a.var)
        print(f"{a.city}: median cell {a.var} in {a.a} and {a.b}; diff = paired median of ({a.b} - {a.a})")
        print(t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    elif a.cmd == "s1-info":
        city = get_city(a.city)
        for month in (m.strip() for m in a.months.split(",")):
            rows = scene_table(search_s1(city, month))
            print(f"{a.city} {month}: {len(rows)} Sentinel-1 scenes")
            for r in rows:
                print(f"  {r['date']}  {r['platform']:<4} {r['orbit']:<11} relative orbit {r['rel_orbit']}  {r['mode']}")
            groups = {}
            for r in rows:
                key = (r["platform"], r["orbit"], r["rel_orbit"])
                groups[key] = groups.get(key, 0) + 1
            print("  groups: " + "; ".join(f"{k[0]} {k[1]} orbit {k[2]} x{v}" for k, v in sorted(groups.items())))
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
    elif a.cmd in ("catalog", "publish"):
        r2 = load_settings()["r2"]
        cities = [get_city(c) for c in (a.city or load_cities())]
        data = ROOT / "data"
        window = tuple(load_settings().get("publish", {}).get("change", [])) or None
        mcfg = load_settings().get("model", {})
        mwin = (mcfg["from"], mcfg["to"]) if mcfg.get("publish") else None
        cat = catalog.build(cities, data, r2["public_url"], r2["prefix"], window, mwin)
        path = catalog.write(cat, data / "stac", r2["public_url"], r2["prefix"])
        items = sum(1 for _ in cat.get_items(recursive=True))
        print(f"STAC catalog: {len(cities)} collections, {items} items -> {path}")
        if a.cmd == "publish":
            months = {c.key: [i.id.removeprefix(f"{c.key}-") for i in cat.get_child(f"ugm-{c.key}").get_items()]
                      for c in cities}
            pairs = store.plan(cities, months, data, r2["prefix"], window, mwin)
            if a.dry_run and not all(os.environ.get(v) for v in store.ENV):
                s3, remote = None, {}
                print("no R2 keys set: listing every file")
            else:
                s3 = store.client()
                remote = store.remote_etags(s3, r2["bucket"], r2["prefix"])
            counts, sent = {}, 0
            for k, action, size in store.sync(pairs, s3, r2["bucket"], remote, a.dry_run):
                counts[action] = counts.get(action, 0) + 1
                sent += size
                if action != "unchanged":
                    print(f"{action:>12}  {size / 1e6:6.2f} MB  {k}", flush=True)
            print(", ".join(f"{v} {k}" for k, v in counts.items()) + f"; {sent / 1e6:.1f} MB")
            print(f"catalog: {r2['public_url']}/{r2['prefix']}/stac/catalog.json")
    elif a.cmd == "land":
        t0 = time.time()
        done = {}
        for month, status in land_city(get_city(a.city), a.out, ROOT / "data" / "cache", a.res):
            done[month] = status
            print(f"{a.city} {month}: {status}", flush=True)
        ok = sum(v == "ok" for v in done.values())
        print(f"{ok} of {len(done)} months updated in {time.time() - t0:.0f} s")
    elif a.cmd == "change":
        df, sm, stem = change(
            get_city(a.city), a.month_a, a.month_b, a.out, a.res, a.threshold, a.confirm_vv if a.confirm_vv >= 0 else None, a.confirm_ndbi
        )
        print_change(f"{a.city} {a.month_a} -> {a.month_b}", df, sm, stem)
    elif a.cmd == "season-change":
        city = get_city(a.city)
        wa = plan_months(city, *parse_window(a.a), only_dry=not a.all_months)
        wb = plan_months(city, *parse_window(a.b), only_dry=not a.all_months)
        df, sm, stem = change_windows(
            city, wa, wb, a.out, a.res, a.threshold, a.confirm_vv if a.confirm_vv >= 0 else None, a.confirm_ndbi
        )
        print(f"window A: {len(sm['months_a'])} months {sm['months_a'][0]} to {sm['months_a'][-1]}; "
              f"window B: {len(sm['months_b'])} months {sm['months_b'][0]} to {sm['months_b'][-1]}")
        print_change(f"{a.city} season median", df, sm, stem)
    elif a.cmd == "model":
        from ugm.model import run as growth_model

        cfg = load_settings().get("model", {})
        sm = growth_model(
            get_city(a.city), a.month_a or cfg.get("from", "2021-01"), a.month_b or cfg.get("to", "2025-01"),
            a.out, ROOT / "data" / "cache", ROOT / "data" / "drivers", a.samples, a.block_km, a.test,
            cfg.get("radius_m", 500.0), not a.no_roads, not a.raw_label, a.seed, log=lambda s: print(s, flush=True),
        )
        print_model(sm)


if __name__ == "__main__":
    main()
