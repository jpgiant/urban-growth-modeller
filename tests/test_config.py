import pytest
from pydantic import ValidationError

from ugm.config import City, load_cities, load_settings

GOOD = dict(key="x", name="X", country="IN", bbox=(72.78, 18.89, 73.05, 19.30), epsg=32643,
            baseline="2019-01", start="2024-01", dry_months=[1, 2])


def test_repo_cities_load():
    cities = load_cities()
    assert {"mumbai", "dubai", "nairobi"} <= set(cities)


def test_settings_load():
    assert load_settings()["stac"]["s2_collection"]


def test_good_city():
    assert City(**GOOD).epsg == 32643


def test_bbox_swapped_is_rejected():
    with pytest.raises(ValidationError):
        City(**{**GOOD, "bbox": (18.89, 72.78, 19.30, 73.05)})


def test_wrong_utm_zone_is_rejected():
    with pytest.raises(ValidationError):
        City(**{**GOOD, "epsg": 32640})  # zone 40N


def test_southern_hemisphere_zone():
    nbo = {**GOOD, "bbox": (36.70, -1.40, 36.98, -1.16), "epsg": 32737}
    assert City(**nbo).epsg == 32737


def test_bad_month_is_rejected():
    with pytest.raises(ValidationError):
        City(**{**GOOD, "baseline": "2019-13"})
