import json

import pandas as pd

from ugm.catalog import build, month_span, month_summary, write
from ugm.config import City

CITY = City(key="x", name="X", country="IN", bbox=(72.8, 18.9, 73.0, 19.1), epsg=32643,
            baseline="2021-01", start="2024-01", dry_months=[1])
BASE = "https://pub.example.r2.dev"


def stacked():
    rows = []
    for month, valid, usable in (("2021-01", 100.0, True), ("2025-01", 70.0, False)):
        rows += [{"cell_id": c, "month": month, "n_valid": n, "n_land": n // 2, "builtup_share": s,
                  "month_valid_pct": valid, "month_usable": usable}
                 for c, n, s in (("a", 900, 0.2), ("b", 100, 1.0))]
    return pd.DataFrame(rows)


def data_root(tmp_path, months=("2021-01", "2025-01")):
    (tmp_path / "stats" / "h3").mkdir(parents=True)
    stacked().to_parquet(tmp_path / "stats" / "h3" / "x.parquet")
    for m in months:
        d = tmp_path / "out" / "x" / m
        d.mkdir(parents=True)
        (d / "builtup.tif").write_bytes(b"0")
    return tmp_path


def test_month_summary_weighted():
    s = month_summary(stacked()).set_index("month")
    assert abs(s.loc["2021-01", "builtup_share"] - 0.28) < 1e-9
    assert abs(s.loc["2021-01", "builtup_share_land"] - 0.56) < 1e-9
    assert not s.loc["2025-01", "usable"]


def test_month_span_covers_month():
    a, b = month_span("2024-02")
    assert a.isoformat() == "2024-02-01T00:00:00+00:00" and b.day == 29 and b.hour == 23


def test_items_only_for_months_with_a_mask(tmp_path):
    cat = build([CITY], data_root(tmp_path, months=("2021-01",)), BASE, "ugm")
    items = list(cat.get_items(recursive=True))
    assert [i.id for i in items] == ["x-2021-01"]
    it = items[0]
    assert it.properties["ugm:usable"] is True and it.properties["proj:code"] == "EPSG:32643"
    assert it.assets["builtup"].href == f"{BASE}/ugm/x/2021-01/builtup.tif"
    col = cat.get_child("ugm-x")
    assert col.assets["h3"].href == f"{BASE}/ugm/stats/h3/x.parquet" and "admin" not in col.assets


def test_written_catalog_has_public_links(tmp_path):
    root = data_root(tmp_path)
    path = write(build([CITY], root, BASE, "ugm"), root / "stac", BASE, "ugm")
    files = sorted(p.relative_to(root / "stac").as_posix() for p in (root / "stac").rglob("*.json"))
    assert files == ["catalog.json", "ugm-x/collection.json", "ugm-x/x-2021-01/x-2021-01.json",
                     "ugm-x/x-2025-01/x-2025-01.json"]
    links = json.loads(path.read_text())["links"]
    self_link = next(x for x in links if x["rel"] == "self")
    assert self_link["href"] == f"{BASE}/ugm/stac/catalog.json"
    item = json.loads((root / "stac" / "ugm-x" / "x-2025-01" / "x-2025-01.json").read_text())
    assert item["properties"]["ugm:valid_pct"] == 70.0 and item["properties"]["start_datetime"] == "2025-01-01T00:00:00Z"


def test_change_asset_when_table_exists(tmp_path):
    root = data_root(tmp_path)
    (root / "out" / "x" / "change_2021-01_2025-01_r9.parquet").write_bytes(b"c")
    col = build([CITY], root, BASE, "ugm", ("2021-01", "2025-01")).get_child("ugm-x")
    assert col.assets["change"].href == f"{BASE}/ugm/stats/change/x_2021-01_2025-01.parquet"
    assert col.assets["change"].description.startswith("From 2021-01 to 2025-01")


def test_growth_assets_when_model_exists(tmp_path):
    root = data_root(tmp_path)
    d = root / "out" / "x" / "model_2021-01_2025-01"
    d.mkdir()
    (d / "growth_prob_h3_r9.parquet").write_bytes(b"g")
    (d / "model.json").write_text('{"test": {"auc_full": 0.81}}')
    col = build([CITY], root, BASE, "ugm", None, ("2021-01", "2025-01")).get_child("ugm-x")
    assert col.assets["growth"].href == f"{BASE}/ugm/stats/model/x_2021-01_2025-01.parquet"
    assert col.assets["growth_prob"].href == f"{BASE}/ugm/x/model_2021-01_2025-01/growth_prob.tif"
    assert "2025-01" in col.assets["growth_model"].description
    assert col.assets["growth"].extra_fields["ugm:auc"] == 0.81
    assert "growth" not in build([CITY], root, BASE, "ugm").get_child("ugm-x").assets
