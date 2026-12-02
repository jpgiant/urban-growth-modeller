# Urban Growth Modeller

![ci](https://github.com/jpgiant/urban-growth-modeller/actions/workflows/ci.yml/badge.svg)

Monthly built-up and vegetation indicators for any city, from open Sentinel-2 and Sentinel-1 data,
published as COGs, GeoParquet and a STAC catalog. Demo cities: Mumbai, Dubai, Nairobi.

Status: in development.

## Quick start (Windows, Miniforge Prompt)

    conda env create -f environment.yml
    conda activate ugm
    pip install -e .
    pytest
    python -m ugm.search --city mumbai --month 2025-01

## Monthly update

Runs on a local machine (Sentinel-2 composites are 80-100 MB per city-month). Per city:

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

Upload keys are read from environment variables (never from files in the repo):

    conda env config vars set R2_ACCOUNT_ID=... R2_ACCESS_KEY_ID=... R2_SECRET_ACCESS_KEY=... -n ugm

Published catalog: https://pub-8482edc687634c34b8d7dcae8683aef2.r2.dev/ugm/stac/catalog.json

## Tests

    ruff check src tests
    pytest -q

CI runs both on every push. Tests marked `network` (STAC, R2) are skipped by default.
