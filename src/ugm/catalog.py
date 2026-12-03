"""STAC catalog of the published outputs: one collection per city, one item per city-month."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pystac
from shapely.geometry import box, mapping

from ugm.config import City

PROJ = "https://stac-extensions.github.io/projection/v2.0.0/schema.json"
ATTRIBUTION = "Contains modified Copernicus Sentinel data processed by ugm."


def month_span(month: str) -> tuple[datetime, datetime]:
    start = pd.Period(month, freq="M").start_time.to_pydatetime().replace(tzinfo=timezone.utc)
    end = pd.Period(month, freq="M").end_time.floor("s").to_pydatetime().replace(tzinfo=timezone.utc)
    return start, end


def month_summary(h3: pd.DataFrame) -> pd.DataFrame:
    """Per-month valid_pct, usable and pixel-weighted built-up shares from a stacked H3 table."""
    df = h3.assign(_built=h3["builtup_share"] * h3["n_valid"])
    agg = {"_built": ("_built", "sum"), "_n": ("n_valid", "sum"),
           "valid_pct": ("month_valid_pct", "first"), "usable": ("month_usable", "first")}
    if "n_land" in df:
        agg["_land"] = ("n_land", "sum")
    out = df.groupby("month", sort=True).agg(**agg).reset_index()
    out["builtup_share"] = out["_built"] / out["_n"]
    if "_land" in out:
        out["builtup_share_land"] = out["_built"] / out["_land"]
    return out.drop(columns=[c for c in out.columns if c.startswith("_")])


def key(prefix: str, *parts: str) -> str:
    return "/".join([prefix, *parts])


def city_collection(city: City, summary: pd.DataFrame, base: str, prefix: str, tables: dict[str, str],
                    admin_meta: dict | None = None, auc: float | None = None) -> pystac.Collection:
    geom = mapping(box(*city.bbox))
    spans = [month_span(m) for m in summary["month"]]
    col = pystac.Collection(
        id=f"ugm-{city.key}",
        title=f"{city.name} monthly built-up",
        description=(f"Monthly built-up mask of {city.name} at 10 m from Sentinel-2 and Sentinel-1, "
                     f"with H3 and admin-unit statistics. {ATTRIBUTION}"),
        extent=pystac.Extent(
            pystac.SpatialExtent([list(city.bbox)]),
            pystac.TemporalExtent([[spans[0][0], spans[-1][1]]]),
        ),
        license="CC-BY-4.0",
        providers=[pystac.Provider("Copernicus / ESA", roles=[pystac.ProviderRole.PRODUCER],
                                   url="https://dataspace.copernicus.eu")],
    )
    titles = {
        "h3": ("H3 resolution 9 statistics, all months", "application/vnd.apache.parquet"),
        "admin": ("Admin-unit statistics, all months", "application/vnd.apache.parquet"),
        "admin_units": ("Admin units clipped to the city box", "application/geo+json"),
        "change": ("Cell change between two months, with radar confirmation", "application/vnd.apache.parquet"),
        "growth": ("Growth probability per H3 cell", "application/vnd.apache.parquet"),
        "growth_model": ("Growth model coefficients and test scores", "application/json"),
        "growth_prob": ("Growth probability, 0-100 per open pixel", pystac.MediaType.COG),
    }
    for name, path in tables.items():
        title, media = titles[name]
        desc = None
        if name.startswith("admin") and admin_meta:
            desc = (f"Boundaries: geoBoundaries {admin_meta.get('boundaryType', '')} "
                    f"({admin_meta.get('boundarySource', '')}), license {admin_meta.get('boundaryLicense', 'see source')}.")
        if name == "change":
            a, b = Path(path).stem.split("_")[-2:]
            desc = f"From {a} to {b}; H3 resolution 9."
        if name.startswith("growth"):
            stem = Path(path).parent.name if name == "growth_prob" else Path(path).stem
            a, b = stem.split("_")[-2:]
            desc = (f"Chance that land open in {b} is built up within a similar period, "
                    f"from a logistic regression on {a} to {b} growth.")
        href = key(prefix, path) if name == "growth_prob" else key(prefix, "stats", path)
        extra = {"ugm:auc": auc} if name == "growth" and auc is not None else None
        col.add_asset(name, pystac.Asset(f"{base}/{href}", title=title, description=desc,
                                         media_type=media, roles=["data"], extra_fields=extra))
    for r, (start, end) in zip(summary.itertuples(index=False), spans):
        props = {"start_datetime": start.isoformat().replace("+00:00", "Z"),
                 "end_datetime": end.isoformat().replace("+00:00", "Z"),
                 "proj:code": f"EPSG:{city.epsg}",
                 "ugm:valid_pct": round(float(r.valid_pct), 1),
                 "ugm:usable": bool(r.usable),
                 "ugm:builtup_share": round(float(r.builtup_share), 4)}
        if hasattr(r, "builtup_share_land"):
            props["ugm:builtup_share_land"] = round(float(r.builtup_share_land), 4)
        item = pystac.Item(id=f"{city.key}-{r.month}", geometry=geom, bbox=list(city.bbox),
                           datetime=None, properties=props, stac_extensions=[PROJ])
        item.add_asset("builtup", pystac.Asset(
            f"{base}/{key(prefix, city.key, r.month, 'builtup.tif')}",
            title="Built-up mask", description="1 built-up, 0 not built-up, 255 no data",
            media_type=pystac.MediaType.COG, roles=["data"]))
        col.add_item(item)
    return col


def build(
    cities: list[City], data_root: Path, base: str, prefix: str, change: tuple[str, str] | None = None,
    model: tuple[str, str] | None = None,
) -> pystac.Catalog:
    """Catalog from the stacked stats files; months without a local mask are left out."""
    cat = pystac.Catalog(id="ugm", title="Urban Growth Modeller",
                         description=f"Monthly built-up maps and statistics for {', '.join(c.name for c in cities)}.")
    stats = Path(data_root) / "stats"
    for city in cities:
        h3_file = stats / "h3" / f"{city.key}.parquet"
        if not h3_file.exists():
            raise SystemExit(f"missing {h3_file}; run `ugm collect --city {city.key}` first")
        summary = month_summary(pd.read_parquet(h3_file))
        masks = Path(data_root) / "out" / city.key
        summary = summary[[(masks / m / "builtup.tif").exists() for m in summary["month"]]]
        tables = {"h3": f"h3/{city.key}.parquet"}
        for name, rel in (("admin", f"admin/{city.key}.parquet"), ("admin_units", f"admin/{city.key}_units.geojson")):
            if (stats / rel).exists():
                tables[name] = rel
        if change and (Path(data_root) / "out" / city.key / f"change_{change[0]}_{change[1]}_r9.parquet").exists():
            tables["change"] = f"change/{city.key}_{change[0]}_{change[1]}.parquet"
        auc = None
        if model:
            a, b = model
            src = Path(data_root) / "out" / city.key / f"model_{a}_{b}"
            if (src / "growth_prob_h3_r9.parquet").exists():
                tables["growth"] = f"model/{city.key}_{a}_{b}.parquet"
                tables["growth_model"] = f"model/{city.key}_{a}_{b}.json"
                tables["growth_prob"] = f"{city.key}/model_{a}_{b}/growth_prob.tif"
                if (src / "model.json").exists():
                    auc = json.loads((src / "model.json").read_text(encoding="utf-8")).get("test", {}).get("auc_full")
        meta = None
        if city.admin_level:
            m = Path(data_root) / "admin" / f"{city.admin_iso3}_{city.admin_level}.json"
            meta = json.loads(m.read_text(encoding="utf-8")) if m.exists() else None
        cat.add_child(city_collection(city, summary, base, prefix, tables, meta, auc))
    return cat


def write(cat: pystac.Catalog, folder: Path, base: str, prefix: str) -> Path:
    """Save with absolute links under the public URL; files land in folder."""
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    root = f"{base}/{prefix}/stac"
    cat.normalize_hrefs(root)
    cat.save(pystac.CatalogType.ABSOLUTE_PUBLISHED, dest_href=str(folder))
    return folder / "catalog.json"
