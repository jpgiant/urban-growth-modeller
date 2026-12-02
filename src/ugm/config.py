"""City and pipeline configuration."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
BUILTUP_KEYS = {"ndvi_max", "ndbi_min", "mndwi_max", "vv_min_db"}


class City(BaseModel):
    key: str
    name: str
    country: str
    bbox: tuple[float, float, float, float]
    epsg: int
    resolution: int = 10
    baseline: str
    start: str
    dry_months: list[int]
    admin_level: str | None = None  # geoBoundaries level, e.g. "ADM2"; None = H3 only
    admin_iso3: str | None = None  # geoBoundaries country code
    aoi_file: str | None = None
    builtup: dict[str, float] = {}

    @field_validator("builtup")
    @classmethod
    def _builtup_keys(cls, v):
        bad = set(v) - BUILTUP_KEYS
        if bad:
            raise ValueError(f"unknown built-up override(s) {sorted(bad)}; allowed: {sorted(BUILTUP_KEYS)}")
        return v

    @field_validator("bbox")
    @classmethod
    def _bbox_ok(cls, v):
        min_lon, min_lat, max_lon, max_lat = v
        if not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90):
            raise ValueError(f"bbox must be [min_lon, min_lat, max_lon, max_lat] in WGS84, got {v}")
        return v

    @field_validator("epsg")
    @classmethod
    def _utm_ok(cls, v):
        if not (32601 <= v <= 32660 or 32701 <= v <= 32760):
            raise ValueError(f"epsg must be a WGS84 UTM zone (326xx/327xx), got {v}")
        return v

    @field_validator("dry_months")
    @classmethod
    def _months_ok(cls, v):
        if not v or any(m < 1 or m > 12 for m in v):
            raise ValueError(f"dry_months must be 1-12, got {v}")
        return v

    @field_validator("baseline", "start")
    @classmethod
    def _yyyy_mm(cls, v):
        y, _, m = v.partition("-")
        if len(y) != 4 or not y.isdigit() or not m.isdigit() or not 1 <= int(m) <= 12:
            raise ValueError(f"expected 'YYYY-MM', got {v!r}")
        return v

    @model_validator(mode="after")
    def _admin_pair(self):
        if (self.admin_level is None) != (self.admin_iso3 is None):
            raise ValueError(f"{self.key}: admin_level and admin_iso3 go together")
        return self

    @model_validator(mode="after")
    def _zone_matches_bbox(self):
        lon = (self.bbox[0] + self.bbox[2]) / 2
        lat = (self.bbox[1] + self.bbox[3]) / 2
        zone = int((lon + 180) // 6) + 1
        expected = (32600 if lat >= 0 else 32700) + zone
        if self.epsg != expected:
            raise ValueError(f"{self.key}: bbox centre is in EPSG:{expected}, config says {self.epsg}")
        return self


def load_cities(path: Path | None = None) -> dict[str, City]:
    path = path or CONFIG_DIR / "cities.toml"
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return {k: City(key=k, **v) for k, v in raw.get("cities", {}).items()}


def get_city(key: str, path: Path | None = None) -> City:
    cities = load_cities(path)
    if key not in cities:
        raise KeyError(f"unknown city {key!r}; known: {sorted(cities)}")
    return cities[key]


def load_settings(path: Path | None = None) -> dict:
    path = path or CONFIG_DIR / "settings.toml"
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def builtup_params(city: City, settings: dict | None = None) -> dict:
    """Global built-up thresholds with the city's overrides applied."""
    base = (settings or load_settings())["builtup"]
    return {**base, **city.builtup}
