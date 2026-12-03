# Urban Growth Modeller

![ci](https://github.com/jpgiant/urban-growth-modeller/actions/workflows/ci.yml/badge.svg)

Monthly built-up land for any city from open Sentinel-2 and Sentinel-1 data, with radar-confirmed
change and a growth-probability model. Outputs are published as COGs, GeoParquet and a STAC catalog
on Cloudflare R2, and shown in a static dashboard. Demo cities: Mumbai, Dubai, Nairobi (2021 to 2025).

- Dashboard: https://urbangrowth.pages.dev
- STAC catalog: https://pub-8482edc687634c34b8d7dcae8683aef2.r2.dev/ugm/stac/catalog.json

![Dashboard: where new building is most likely next in Mumbai](docs/img/dashboard-mumbai-next.png)

## System design

```mermaid
flowchart LR
  subgraph SRC["Open data"]
    direction TB
    PC["Planetary Computer STAC<br/>Sentinel-2, Sentinel-1,<br/>Copernicus DEM"]
    OTH["OpenStreetMap roads<br/>geoBoundaries units<br/>ESA WorldCover 2021"]
  end

  subgraph LAP["Processing: ugm CLI + Prefect"]
    direction TB
    COMP["Monthly composite<br/>odc-stac, xarray, dask"] --> IDX["Indices<br/>NDVI, NDBI, MNDWI, VV/VH"]
    IDX --> MASK["Built-up mask, 10 m<br/>validated, audited"]
    MASK --> STATS["Statistics<br/>H3 r9, admin units"]
    STATS --> CHG["Change<br/>radar-confirmed"]
    CHG --> MOD["Growth model<br/>logistic regression"]
  end

  subgraph R2["Cloudflare R2"]
    direction TB
    COG["COGs<br/>masks, growth probability"]
    PQ["GeoParquet<br/>H3, admin, change, model"]
    STAC["STAC catalog"]
  end

  subgraph WEB["Cloudflare Pages"]
    DASH["Dashboard<br/>MapLibre, DuckDB-WASM, h3-js"]
  end

  GH["GitHub Actions<br/>ruff, pytest"]

  SRC --> LAP
  LAP -- "ugm publish" --> R2
  R2 -- "read over HTTPS" --> WEB
  GH -. "checks every push" .-> LAP
```

Processing runs once a month (`ugm publish` uploads only changed files); the dashboard
is static and reads everything directly from R2, so hosting costs nothing.

Cities are defined in `config/cities.toml` (bbox, UTM zone, dry months, admin level, optional
threshold overrides). Adding a city needs no code change.

## Method

**Built-up mask.** A pixel is built-up when NDVI <= 0.35, NDBI >= -0.20, MNDWI <= 0 and
S1 VV >= -8 dB. Thresholds were tuned on Mumbai 2021-01 against ESA WorldCover 2021
(`ugm tune`, checkerboard split). Dubai and Nairobi use per-city overrides
(NDVI 0.50 / VV -11 dB and NDVI 0.45 / VV -9 dB) because the default under-counted built-up there.

**Month quality.** `ugm audit` flags months under 80% valid pixels (cloud, gaps) and radar drift;
flagged months are kept out of change figures. Same-month comparisons (January to January) are
used because monsoon and rainy seasons shift NDVI.

**Change.** H3 r9 cells are compared between 2021-01 and 2025-01; a built-up share change of 20
points or more is a gain or loss. A gain counts only where S1 VV also rises by at least 1 dB; a
loss needs VV -1 dB and an NDBI fall of 0.05. This removes most optical flicker caused by greener
or drier seasons. Built-up cells where VV rises by 2 dB or more without a class change are
reported as densification (shown for Nairobi, where it clearly exceeds the noise floor).

**Growth model.** Pixels open (not built-up, not water) in 2021-01 are labelled 1 if built-up in
2025-01 and in at least one other 2025 month, inside a radar-confirmed gain cell; otherwise 0.
Drivers: log distance to built-up, built-up share within 500 m, log distance to main roads (OSM
motorway to secondary), slope and elevation (Copernicus DEM 30 m). Logistic regression on a
balanced sample (20,000 per class) with a prior correction to the real growth rate. Testing uses
2 km spatial blocks, 30% held out, scored by AUC against a distance-only baseline and by decile
calibration. The final model is refit on all blocks and applied to the 2025 situation, giving
`growth_prob.tif` (0-100 per open pixel) and an H3 table.

## Results

Built-up mask vs ESA WorldCover 2021 (2021-01, F1): Mumbai 0.73 (precision 0.68, recall 0.79),
Dubai 0.755, Nairobi 0.79.

Confirmed change, 2021-01 to 2025-01:

| City    | Raw mask change | Radar-confirmed change | Note |
|---------|-----------------|------------------------|------|
| Mumbai  | -2.9 km2        | +9.2 km2               | core is saturated; vertical growth not visible to the mask |
| Dubai   | +50.1 km2       | +48.7 km2              | large planned estates |
| Nairobi | -21.8 km2       | +1.8 km2               | raw loss is greener vegetation in 2025; 274 cells densified |

![Dashboard: confirmed change and densification in Nairobi, 2021 to 2025](docs/img/dashboard-nairobi-change.png)

Growth model, 2021-01 to 2025-01:

| City    | Open land that grew | AUC (held-out) | AUC distance only | On dashboard |
|---------|---------------------|----------------|-------------------|--------------|
| Mumbai  | 2.32% (13.7 km2)    | 0.806          | 0.773             | yes |
| Nairobi | 1.09% (6.2 km2)     | 0.812          | 0.746             | yes |
| Dubai   | 12.3% (54 km2)      | 0.641          | 0.629             | no (AUC < 0.7) |

Odds ratios per standard deviation:

| Driver                   | Mumbai | Nairobi | Dubai |
|--------------------------|--------|---------|-------|
| log distance to built-up | 0.47   | 0.52    | 0.64  |
| built-up share, 500 m    | 1.61   | 1.85    | 0.88  |
| log distance to road     | 0.89   | 1.14    | 0.92  |
| slope                    | 0.72   | 0.52    | 0.96  |
| elevation                | 0.40   | 0.76    | 0.78  |

In Mumbai and Nairobi growth clusters next to existing built-up land and avoids steep ground,
and the model ranks held-out growth well. Dubai's growth follows master-planned estates in open
desert, which proximity drivers do not explain; its model is published but not shown on the map.
The dashboard hides the growth view for any city with AUC below 0.7 (`ugm:auc` on the STAC asset).

## Outputs

Per city on R2 (`ugm/`):

- `{city}/{month}/builtup.tif`: built-up mask COG (1 built-up, 0 not, 255 no data)
- `stats/h3/{city}.parquet`, `stats/admin/{city}.parquet`: monthly H3 r9 and admin-unit statistics
- `stats/change/{city}_2021-01_2025-01.parquet`: cell change with radar confirmation
- `{city}/model_2021-01_2025-01/growth_prob.tif`, `stats/model/{city}_2021-01_2025-01.{parquet,json}`:
  growth probability, per-cell table, coefficients and test scores

All are listed in the STAC catalog. GeoTIFFs open in QGIS or ArcGIS; Parquet in QGIS 3.36+,
GeoPandas or DuckDB.

## Quick start (Windows, Miniforge Prompt)

    conda env create -f environment.yml
    conda activate ugm
    pip install -e .
    pytest
    python -m ugm.search --city mumbai --month 2025-01

## Monthly update

Sentinel-2 composites are 80-100 MB per city-month and stay in the local cache. Per city:

    ugm backfill --city mumbai --from 2026-01 --to 2026-01
    ugm audit    --city mumbai
    ugm collect  --city mumbai
    ugm admin    --city mumbai          # cities with admin_level only
    ugm publish  --dry-run
    ugm publish

`backfill` skips months already on disk and, by default, months outside the city's `dry_months`.
Check the `audit` flags before publishing: months under 80% valid pixels are marked not usable and
are kept out of change figures. `publish` rebuilds the STAC catalog and uploads only files whose
MD5 differs from the copy on R2.

H3 tables written before land-pixel counts were added need `ugm land --city <city>` once.

Change and growth model (published windows set in `config/settings.toml`):

    ugm change --city mumbai --from 2021-01 --to 2025-01
    ugm model  --city mumbai            # options: --no-roads, --raw-label, --samples, --block-km

`ugm model` caches the DEM and OSM roads under `data/drivers/{city}/`; the first road download
can take several minutes and falls back across Overpass mirrors.

Upload keys are read from environment variables (never from files in the repo):

    conda env config vars set R2_ACCOUNT_ID=... R2_ACCESS_KEY_ID=... R2_SECRET_ACCESS_KEY=... -n ugm

## Dashboard

`dashboard/` is a static site with no build step: MapLibre GL, DuckDB-WASM for Parquet, h3-js for
hexagons, OpenFreeMap basemap. It reads the STAC catalog and Parquet files directly from R2 (bucket
CORS allows the site origin). Local test: `python -m http.server 8000` inside `dashboard/`.
Deploy: Cloudflare Pages direct upload of the folder.

## Limitations

- Fixed city boxes (about 30 x 30 km); Mumbai covers the island city and suburbs, not the whole
  metropolitan region. Districts cut by the box show only the part inside it.
- A 10 m mask does not see vertical growth; in dense cores, densification shows only as radar change.
- Cloudy and monsoon months read lower or higher; January to January comparisons are the most reliable.
- Growth model: OSM roads are current, not 2021, so road effects are somewhat optimistic. The
  expected amount of growth equals the 2021 to 2025 pace by design. Mumbai under-predicts its middle
  probability bins (growth is more clustered than the model assumes); Nairobi over-predicts its top
  bin. Plans, zoning and new transport are not included.

## Tests

    ruff check src tests
    pytest -q

CI runs both on every push. Tests marked `network` (STAC, R2) are skipped by default.

## Data and licence

Contains modified Copernicus Sentinel data 2021 to 2025. Copernicus DEM GLO-30 (ESA).
Roads: OpenStreetMap contributors (ODbL). Boundaries: geoBoundaries (own licences).
Published outputs: CC BY 4.0.
