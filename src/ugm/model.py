"""Built-up growth probability by logistic regression.

Open land in month a is labelled by whether it is built-up in month b (and in at least one
other month of b's year when such masks exist). Drivers describe month a; the fitted model is
then applied to the land still open in month b.
"""

from __future__ import annotations

import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import rioxarray
import xarray as xr
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ugm.builtup import NODATA
from ugm.config import City, load_settings
from ugm.indices import compute_indices
from ugm.io_cog import load_composite, read_indices, write_cog
from ugm.stats import WATER_MNDWI, pixel_cells

FEATURES = ["log_dist_built", "built_share_near", "log_dist_road", "slope_deg", "elevation_m"]
OVERPASS = (  # public mirrors, tried in turn
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
ROAD_CLASSES = "motorway|trunk|primary|secondary"
PROB_NODATA = 255

# ---------- labels ----------


def labels(base: np.ndarray, target: np.ndarray, water: np.ndarray, confirm: list[np.ndarray]) -> np.ndarray:
    """1 grew, 0 stayed open, -1 not a candidate (built, water or no data in either month).

    With confirm masks, growth also needs built-up in at least one of them.
    """
    cand = (base == 0) & ~water & (target != NODATA)
    grew = target == 1
    if confirm:
        grew &= np.any(np.stack([c == 1 for c in confirm]), axis=0)
    out = np.full(base.shape, -1, dtype=np.int8)
    out[cand] = grew[cand].astype(np.int8)
    return out


# ---------- drivers ----------


def distance_m(feature: np.ndarray, res: float) -> np.ndarray:
    """Distance in metres from each pixel to the nearest True pixel."""
    if not feature.any():
        return np.full(feature.shape, np.inf, dtype="float32")
    return (ndimage.distance_transform_edt(~feature) * res).astype("float32")


def share_near(built: np.ndarray, res: float, radius_m: float) -> np.ndarray:
    """Built-up share in a square window of side 2 * radius_m around each pixel."""
    size = 2 * int(round(radius_m / res)) + 1
    return ndimage.uniform_filter(built.astype("float32"), size=size, mode="constant")


def slope_deg(dem: np.ndarray, res: float) -> np.ndarray:
    gy, gx = np.gradient(dem.astype("float32"), res)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")


def driver_stack(built: np.ndarray, road: np.ndarray | None, dem: np.ndarray, res: float, radius_m: float) -> dict:
    """Driver rasters; log distances use log1p of metres."""
    out = {
        "log_dist_built": np.log1p(distance_m(built, res)),
        "built_share_near": share_near(built, res, radius_m),
        "slope_deg": slope_deg(dem, res),
        "elevation_m": dem.astype("float32"),
    }
    if road is not None:
        out["log_dist_road"] = np.log1p(distance_m(road, res))
    return out


# ---------- sampling and splits ----------


def blocks(shape: tuple[int, int], block_px: int) -> np.ndarray:
    """Block id of every pixel for square blocks of block_px pixels."""
    rows, cols = np.indices(shape)
    ncols = -(-shape[1] // block_px)
    return (rows // block_px) * ncols + cols // block_px


def split_blocks(block_ids: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """Ids of the held-out blocks, drawn from the ids present."""
    ids = np.unique(block_ids)
    n = max(1, int(round(share * len(ids))))
    return rng.choice(ids, size=n, replace=False)


def balanced(idx_pos: np.ndarray, idx_neg: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Up to n of each class; both classes get the size of the smaller one."""
    k = min(n, len(idx_pos), len(idx_neg))
    pos = rng.choice(idx_pos, size=k, replace=False)
    neg = rng.choice(idx_neg, size=k, replace=False)
    idx = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(k, dtype=np.int8), np.zeros(k, dtype=np.int8)])
    return idx, y


# ---------- model ----------


def design(drivers: dict, names: list[str], flat_idx: np.ndarray) -> np.ndarray:
    return np.column_stack([drivers[n].ravel()[flat_idx] for n in names]).astype("float64")


def fit(X: np.ndarray, y: np.ndarray) -> tuple[LogisticRegression, np.ndarray, np.ndarray]:
    """Logistic regression on standardised drivers; returns model, means and standard deviations."""
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    m = LogisticRegression(C=1.0, max_iter=1000)
    m.fit((X - mu) / sd, y)
    return m, mu, sd


def prior_shift(sample_rate: float, true_rate: float) -> float:
    """Intercept correction from a balanced sample to the population rate (King and Zeng 2001)."""
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    return float(logit(true_rate) - logit(sample_rate))


def predict(m: LogisticRegression, mu: np.ndarray, sd: np.ndarray, X: np.ndarray, shift: float = 0.0) -> np.ndarray:
    z = ((X - mu) / sd) @ m.coef_[0] + m.intercept_[0] + shift
    return 1.0 / (1.0 + np.exp(-z))


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    """Mean predicted and observed rate per quantile bin of p."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        s = which == b
        if s.any():
            out.append({"pred": float(p[s].mean()), "obs": float(y[s].mean()), "n": int(s.sum())})
    return out


def evaluate(drivers: dict, names: list[str], lab: np.ndarray, block_ids: np.ndarray, test_share: float,
             n_samples: int, n_eval: int, rng: np.random.Generator) -> dict:
    """Fit on training blocks, score on held-out blocks; full model against distance-only."""
    flat_lab, flat_blk = lab.ravel(), block_ids.ravel()
    cand = np.flatnonzero(flat_lab >= 0)
    test_ids = split_blocks(flat_blk[cand], test_share, rng)
    is_test = np.isin(flat_blk[cand], test_ids)
    train, test = cand[~is_test], cand[is_test]
    y_tr = flat_lab[train]
    idx, y = balanced(train[y_tr == 1], train[y_tr == 0], n_samples, rng)
    if len(idx) == 0 or len(test) == 0:
        raise SystemExit("not enough candidates on both sides of the split; check the masks or the --test share")
    ev = rng.choice(test, size=min(n_eval, len(test)), replace=False)
    y_ev = flat_lab[ev]
    if y_ev.min() == y_ev.max():
        raise SystemExit("held-out blocks contain only one class; try another --seed or a larger --test share")
    true_rate = float(y_tr.mean())
    result = {"train_pixels": int(len(train)), "test_pixels": int(len(test)), "test_blocks": int(len(test_ids)),
              "sample_per_class": int(len(idx) // 2), "growth_rate_train": true_rate}
    for key, cols in (("full", names), ("distance_only", ["log_dist_built"])):
        m, mu, sd = fit(design(drivers, cols, idx), y)
        p = predict(m, mu, sd, design(drivers, cols, ev), prior_shift(0.5, true_rate))
        result[f"auc_{key}"] = float(roc_auc_score(y_ev, p))
        if key == "full":
            result["calibration"] = calibration(p, y_ev)
    return result


def odds_ratios(m: LogisticRegression, names: list[str], sd: np.ndarray) -> list[dict]:
    """Odds ratio per one standard deviation of each driver, with that deviation in driver units."""
    return [{"driver": n, "odds_ratio_per_sd": float(np.exp(c)), "sd": float(s)}
            for n, c, s in zip(names, m.coef_[0], sd)]


# ---------- data access ----------


def read_mask(out_root: Path, city: City, month: str) -> xr.DataArray:
    path = Path(out_root) / city.key / month / "builtup.tif"
    if not path.exists():
        raise SystemExit(f"missing {path}; run `ugm run --city {city.key} --month {month}` first")
    return rioxarray.open_rasterio(path).isel(band=0, drop=True)


def read_water(out_root: Path, cache_root: Path, city: City, month: str) -> np.ndarray:
    """MNDWI water from the month's indices, or from the cached composite."""
    src = Path(out_root) / city.key / month / "indices.tif"
    cache = Path(cache_root) / city.key / month / "s2_composite.tif"
    if src.exists():
        mndwi = read_indices(src)["mndwi"]
    elif cache.exists():
        mndwi = compute_indices(load_composite(cache))["mndwi"]
    else:
        raise SystemExit(f"no indices.tif or cached composite for {city.key} {month}")
    return (mndwi >= WATER_MNDWI).fillna(False).values


def confirm_months(out_root: Path, city: City, month: str) -> list[str]:
    """Other months of month's year with a mask on disk."""
    year = month[:4]
    base = Path(out_root) / city.key
    return sorted(p.name for p in base.glob(f"{year}-??") if p.name != month and (p / "builtup.tif").exists())


def load_dem(city: City, like: xr.DataArray, folder: Path) -> np.ndarray:
    """Copernicus DEM GLO-30 on the mask grid; cached as dem.tif."""
    path = Path(folder) / city.key / "dem.tif"
    if not path.exists():
        import odc.stac
        import planetary_computer
        from pystac_client import Client

        from ugm.load import city_geobox

        s = load_settings()["stac"]
        client = Client.open(s["planetary_computer"], modifier=planetary_computer.sign_inplace)
        items = list(client.search(collections=["cop-dem-glo-30"], bbox=city.bbox).items())
        if not items:
            raise SystemExit("no Copernicus DEM tiles for the city box")
        ds = odc.stac.load(items, bands=["data"], geobox=city_geobox(city), resampling="bilinear")
        dem = ds["data"].max(dim="time").astype("float32").rio.write_crs(f"EPSG:{city.epsg}")
        path.parent.mkdir(parents=True, exist_ok=True)
        dem.rio.to_raster(path, compress="DEFLATE", tiled=True)
    dem = rioxarray.open_rasterio(path).isel(band=0, drop=True)
    if dem.shape != like.shape:
        raise SystemExit(f"grid mismatch: DEM {dem.shape}, mask {like.shape}; delete {path} and rerun")
    return dem.values


def overpass(query: str, requests, rounds: int = 2, wait_s: float = 20.0) -> dict:
    """Overpass JSON; each mirror is tried in turn, with a pause between rounds."""
    import time

    errors = []
    for i in range(rounds):
        for url in OVERPASS:
            try:
                r = requests.post(url, data={"data": query}, timeout=660, headers={"User-Agent": "ugm/0.1"})
                r.raise_for_status()
                return r.json()
            except (requests.RequestException, ValueError) as e:
                errors.append(f"{url.split('/')[2]}: {e.__class__.__name__}")
        if i + 1 < rounds:
            time.sleep(wait_s)
    raise SystemExit("Overpass unavailable (" + "; ".join(errors) + "); try again later or pass --no-roads")


def load_roads(city: City, like: xr.DataArray, folder: Path) -> np.ndarray:
    """Main OSM roads (Overpass) burnt into the mask grid; the line file is cached as roads.geojson."""
    import geopandas as gpd
    from rasterio.features import rasterize
    from shapely.geometry import LineString

    path = Path(folder) / city.key / "roads.geojson"
    if not path.exists():
        import requests

        w, s, e, n = city.bbox
        q = f'[out:json][timeout:600];way["highway"~"^({ROAD_CLASSES})(_link)?$"]({s},{w},{n},{e});out geom;'
        data = overpass(q, requests)
        lines = [LineString([(p["lon"], p["lat"]) for p in el["geometry"]])
                 for el in data.get("elements", []) if len(el.get("geometry", [])) > 1]
        if not lines:
            raise SystemExit("Overpass returned no main roads for the city box")
        path.parent.mkdir(parents=True, exist_ok=True)
        gpd.GeoDataFrame(geometry=lines, crs=4326).to_file(path, driver="GeoJSON")
    roads = gpd.read_file(path).to_crs(city.epsg)
    burnt = rasterize(((g, 1) for g in roads.geometry), out_shape=like.shape,
                      transform=like.rio.transform(), fill=0, all_touched=True, dtype="uint8")
    return burnt.astype(bool)


# ---------- outputs ----------


def prob_raster(p: np.ndarray, like: xr.DataArray, epsg: int) -> xr.DataArray:
    """Probability as 0-100 uint8; 255 = not scored."""
    v = np.where(np.isnan(p), PROB_NODATA, np.round(p * 100)).astype(np.uint8)
    out = xr.DataArray(v[None], dims=("band", "y", "x"), coords={"band": [1], "y": like.y, "x": like.x})
    out.attrs = {"long_name": ("growth_prob",)}
    return out.rio.write_crs(f"EPSG:{epsg}").rio.write_nodata(PROB_NODATA)


def confirmed_cells(out_root: Path, city: City, month_a: str, month_b: str, res: int = 9) -> np.ndarray:
    """H3 cells (uint64) with a radar-confirmed gain in the change table of month_a -> month_b."""
    path = Path(out_root) / city.key / f"change_{month_a}_{month_b}_r{res}.parquet"
    if not path.exists():
        raise SystemExit(f"missing {path.name}; run `ugm change --city {city.key} --from {month_a} --to {month_b}` "
                         "or pass --raw-label")
    df = pd.read_parquet(path, columns=["cell_id", "builtup_delta", "confirmed"])
    ids = df.loc[df["confirmed"] & (df["builtup_delta"] > 0), "cell_id"]
    return np.array([h3.str_to_int(i) for i in ids], dtype=np.uint64)


def hex_table(p: np.ndarray, cells: np.ndarray, res_px: float) -> pd.DataFrame:
    """Per H3 cell: open pixels scored, mean probability and expected new built-up km2."""
    cells = cells.ravel()
    flat = p.ravel()
    ok = ~np.isnan(flat)
    g = pd.DataFrame({"cell": cells[ok], "p": flat[ok]}).groupby("cell", sort=True)["p"]
    out = pd.DataFrame({"n_open": g.size().astype("int32"), "growth_prob": g.mean().astype("float32"),
                        "expected_km2": (g.sum() * res_px**2 / 1e6).astype("float32")}).reset_index()
    ids = [h3.int_to_str(int(c)) for c in out["cell"]]
    ll = [h3.cell_to_latlng(i) for i in ids]
    out.insert(0, "cell_id", ids)
    out.insert(1, "lat", [a for a, _ in ll])
    out.insert(2, "lon", [b for _, b in ll])
    return out.drop(columns="cell")


# ---------- pipeline ----------


def run(city: City, month_a: str, month_b: str, out_root: Path, cache_root: Path, driver_root: Path,
        n_samples: int = 20000, block_km: float = 2.0, test_share: float = 0.3, radius_m: float = 500.0,
        roads: bool = True, radar_label: bool = True, seed: int = 0, log=print) -> dict:
    rng = np.random.default_rng(seed)
    a = read_mask(out_root, city, month_a)
    b = read_mask(out_root, city, month_b)
    if a.shape != b.shape:
        raise SystemExit(f"grid mismatch between {month_a} and {month_b}")
    res = float(abs(a.rio.resolution()[0]))
    conf_months = confirm_months(out_root, city, month_b)
    log(f"label: open in {month_a}, built-up in {month_b}"
        + (f" and in one of {', '.join(conf_months)}" if conf_months else " (no other months to confirm)"))
    confirm = [read_mask(out_root, city, m).values for m in conf_months]
    water = read_water(out_root, cache_root, city, month_a) | read_water(out_root, cache_root, city, month_b)
    lab = labels(a.values, b.values, water, confirm)
    del confirm
    cells = pixel_cells(a.x.values, a.y.values, city.epsg, 9)
    if radar_label:
        keep = confirmed_cells(out_root, city, month_a, month_b)
        log(f"label: growth only inside {len(keep):,} radar-confirmed gain cells")
        lab[(lab == 1) & ~np.isin(cells, keep)] = 0

    log("drivers: elevation (Copernicus DEM)")
    dem = load_dem(city, a, driver_root)
    road = None
    if roads:
        log("drivers: main roads (OpenStreetMap)")
        road = load_roads(city, a, driver_root)
    names = [n for n in FEATURES if roads or n != "log_dist_road"]
    drv_a = driver_stack(a.values == 1, road, dem, res, radius_m)

    log("test: held-out blocks")
    blk = blocks(lab.shape, max(1, int(round(block_km * 1000 / res))))
    ev = evaluate(drv_a, names, lab, blk, test_share, n_samples, 200_000, rng)

    log("fit: all blocks")
    flat = lab.ravel()
    cand = np.flatnonzero(flat >= 0)
    true_rate = float(flat[cand].mean())
    idx, y = balanced(cand[flat[cand] == 1], cand[flat[cand] == 0], n_samples, rng)
    m, mu, sd = fit(design(drv_a, names, idx), y)
    shift = prior_shift(0.5, true_rate)
    del drv_a

    log(f"score: land open in {month_b}")
    drv_b = driver_stack(b.values == 1, road, dem, res, radius_m)
    open_b = (b.values == 0) & ~water
    p = np.full(b.shape, np.nan, dtype="float32")
    rows = np.flatnonzero(open_b.ravel())
    for i in range(0, len(rows), 2_000_000):
        part = rows[i : i + 2_000_000]
        p.ravel()[part] = predict(m, mu, sd, design(drv_b, names, part), shift)

    dest = Path(out_root) / city.key / f"model_{month_a}_{month_b}"
    tif = write_cog(prob_raster(p, b, city.epsg), dest / "growth_prob.tif", resampling="average")
    log("aggregate: H3 cells")
    hexes = hex_table(p, cells, res)
    hexes.to_parquet(dest / "growth_prob_h3_r9.parquet", compression="zstd", index=False)

    summary = {
        "city": city.key, "from": month_a, "to": month_b, "confirm_months": conf_months, "radar_label": radar_label,
        "candidates": int(len(cand)), "grew": int(flat[cand].sum()), "growth_rate": true_rate,
        "drivers": names, "radius_m": radius_m, "block_km": block_km, "seed": seed,
        "intercept": float(m.intercept_[0] + shift), "coef_std": [float(c) for c in m.coef_[0]],
        "mean": mu.tolist(), "sd": sd.tolist(), "odds_ratios": odds_ratios(m, names, sd),
        "test": ev, "open_pixels_scored": int(len(rows)),
        "expected_new_km2": float(np.nansum(p) * res**2 / 1e6),
    }
    (dest / "model.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["paths"] = [str(tif), str(dest / "growth_prob_h3_r9.parquet"), str(dest / "model.json")]
    return summary
