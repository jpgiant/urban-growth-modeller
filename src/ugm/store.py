"""Upload of published outputs to Cloudflare R2 through its S3-compatible API."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from ugm.config import City

ENV = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
MEDIA = {
    ".tif": "image/tiff; application=geotiff; profile=cloud-optimized",
    ".parquet": "application/vnd.apache.parquet",
    ".geojson": "application/geo+json",
    ".json": "application/json",
}


def change_name(city_key: str, window: tuple[str, str] | None) -> str | None:
    return f"change/{city_key}_{window[0]}_{window[1]}.parquet" if window else None


def model_files(city_key: str, window: tuple[str, str]) -> list[tuple[str, str]]:
    """(path under data/out, object key under the prefix) for one city's growth model."""
    a, b = window
    src = f"{city_key}/model_{a}_{b}"
    return [(f"{src}/growth_prob.tif", f"{city_key}/model_{a}_{b}/growth_prob.tif"),
            (f"{src}/growth_prob_h3_r9.parquet", f"stats/model/{city_key}_{a}_{b}.parquet"),
            (f"{src}/model.json", f"stats/model/{city_key}_{a}_{b}.json")]


def plan(
    cities: list[City],
    months: dict[str, list[str]],
    data_root: Path,
    prefix: str,
    change: tuple[str, str] | None = None,
    model: tuple[str, str] | None = None,
) -> list[tuple[Path, str]]:
    """(local file, object key) pairs: masks and stats first, STAC files last."""
    root = Path(data_root)
    pairs = []
    for city in cities:
        for m in months.get(city.key, []):
            pairs.append((root / "out" / city.key / m / "builtup.tif", f"{prefix}/{city.key}/{m}/builtup.tif"))
        for rel in (f"h3/{city.key}.parquet", f"admin/{city.key}.parquet", f"admin/{city.key}_units.geojson"):
            pairs.append((root / "stats" / rel, f"{prefix}/stats/{rel}"))
        if change:
            src = root / "out" / city.key / f"change_{change[0]}_{change[1]}_r9.parquet"
            pairs.append((src, f"{prefix}/stats/{change_name(city.key, change)}"))
        if model:
            pairs += [(root / "out" / s, f"{prefix}/{k}") for s, k in model_files(city.key, model)]
    stac = root / "stac"
    if stac.exists():
        pairs += [(f, f"{prefix}/stac/{f.relative_to(stac).as_posix()}") for f in sorted(stac.rglob("*.json"))]
    return [(f, k) for f, k in pairs if f.exists()]


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def client():
    missing = [v for v in ENV if not os.environ.get(v)]
    if missing:
        raise SystemExit(f"missing environment variable(s): {', '.join(missing)}")
    import boto3
    from botocore.config import Config

    try:  # botocore >= 1.36 adds checksums by default; R2 does not need them
        cfg = Config(request_checksum_calculation="when_required", response_checksum_validation="when_required")
    except TypeError:
        cfg = Config()
    return boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=cfg,
    )


def remote_etags(s3, bucket: str, prefix: str) -> dict[str, str]:
    """Object key -> ETag (MD5 for single-part uploads) under prefix."""
    out = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{prefix}/"):
        for o in page.get("Contents", []):
            out[o["Key"]] = o["ETag"].strip('"')
    return out


def sync(pairs: list[tuple[Path, str]], s3, bucket: str, remote: dict[str, str], dry_run: bool = False):
    """Yield (key, action, bytes); unchanged files are skipped by MD5. Single-part puts keep ETag = MD5."""
    for path, k in pairs:
        if remote.get(k) == md5(path):
            yield k, "unchanged", 0
            continue
        size = path.stat().st_size
        if not dry_run:
            with open(path, "rb") as f:
                s3.put_object(Bucket=bucket, Key=k, Body=f, ContentType=MEDIA.get(path.suffix, "application/octet-stream"))
        yield k, ("would upload" if dry_run else "uploaded"), size
