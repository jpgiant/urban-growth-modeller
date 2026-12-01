from datetime import datetime, timezone
from types import SimpleNamespace

from ugm.s1 import scene_table


def item(day, platform, orbit, rel):
    return SimpleNamespace(
        datetime=datetime(2021, 1, day, 2, 0, tzinfo=timezone.utc),
        properties={
            "platform": platform,
            "sat:orbit_state": orbit,
            "sat:relative_orbit": rel,
            "sar:instrument_mode": "IW",
        },
    )


def test_scene_table_sorted_and_labelled():
    rows = scene_table([item(10, "SENTINEL-1B", "descending", 5), item(3, "SENTINEL-1A", "ascending", 100)])
    assert [r["date"][:10] for r in rows] == ["2021-01-03", "2021-01-10"]
    assert rows[0]["platform"] == "S1A" and rows[0]["orbit"] == "ascending"
    assert rows[1]["platform"] == "S1B" and rows[1]["rel_orbit"] == 5
