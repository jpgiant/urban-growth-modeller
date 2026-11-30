"""Sentinel-2 L2A scene search via STAC."""

from __future__ import annotations

import argparse
import calendar

from pystac_client import Client

from ugm.config import get_city, load_settings


def month_range(month: str) -> str:
    """'2025-01' -> '2025-01-01/2025-01-31'."""
    y, m = (int(p) for p in month.split("-"))
    last = calendar.monthrange(y, m)[1]
    return f"{y:04d}-{m:02d}-01/{y:04d}-{m:02d}-{last:02d}"


def search_s2(city_key: str, month: str) -> list:
    city = get_city(city_key)
    s = load_settings()["stac"]
    client = Client.open(s["earth_search"])
    search = client.search(
        collections=[s["s2_collection"]],
        bbox=city.bbox,
        datetime=month_range(month),
        query={"eo:cloud_cover": {"lt": s["max_cloud_cover"]}},
    )
    return list(search.items())


def main() -> None:
    p = argparse.ArgumentParser(description="List Sentinel-2 L2A scenes for a city-month.")
    p.add_argument("--city", required=True)
    p.add_argument("--month", required=True, help="YYYY-MM")
    a = p.parse_args()
    items = search_s2(a.city, a.month)
    print(f"{len(items)} Sentinel-2 scenes for {a.city} {a.month}")
    for it in sorted(items, key=lambda i: i.datetime):
        tile = it.properties.get("s2:mgrs_tile") or it.properties.get("grid:code", "")
        print(f"  {it.datetime:%Y-%m-%d}  tile {tile:<12} cloud {it.properties['eo:cloud_cover']:5.1f}%")


if __name__ == "__main__":
    main()
