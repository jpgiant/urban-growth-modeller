from ugm.config import City
from ugm.store import md5, plan, sync

CITY = City(key="x", name="X", country="IN", bbox=(72.8, 18.9, 73.0, 19.1), epsg=32643,
            baseline="2021-01", start="2024-01", dry_months=[1])


class FakeS3:
    def __init__(self):
        self.puts = []

    def put_object(self, Bucket, Key, Body, ContentType):
        self.puts.append((Key, ContentType, Body.read()))


def files(root):
    for rel, data in (("out/x/2021-01/builtup.tif", b"mask"), ("stats/h3/x.parquet", b"h3"),
                      ("stac/catalog.json", b"{}"), ("stac/ugm-x/collection.json", b"{}")):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


def test_plan_keys_data_first_and_missing_files_skipped(tmp_path):
    pairs = plan([CITY], {"x": ["2021-01", "2025-01"]}, files(tmp_path), "ugm")
    assert [k for _, k in pairs] == ["ugm/x/2021-01/builtup.tif", "ugm/stats/h3/x.parquet",
                                     "ugm/stac/catalog.json", "ugm/stac/ugm-x/collection.json"]


def test_sync_skips_unchanged_and_sets_media_type(tmp_path):
    pairs = plan([CITY], {"x": ["2021-01"]}, files(tmp_path), "ugm")
    remote = {"ugm/stats/h3/x.parquet": md5(tmp_path / "stats/h3/x.parquet")}
    s3 = FakeS3()
    actions = {k: a for k, a, _ in sync(pairs, s3, "b", remote)}
    assert actions["ugm/stats/h3/x.parquet"] == "unchanged"
    assert [p[0] for p in s3.puts] == ["ugm/x/2021-01/builtup.tif", "ugm/stac/catalog.json", "ugm/stac/ugm-x/collection.json"]
    assert s3.puts[0][1].startswith("image/tiff") and s3.puts[0][2] == b"mask"


def test_dry_run_uploads_nothing(tmp_path):
    pairs = plan([CITY], {"x": ["2021-01"]}, files(tmp_path), "ugm")
    s3 = FakeS3()
    actions = [a for _, a, _ in sync(pairs, s3, "b", {}, dry_run=True)]
    assert set(actions) == {"would upload"} and s3.puts == []


def test_change_table_published_when_window_set(tmp_path):
    root = files(tmp_path)
    (root / "out/x/change_2021-01_2025-01_r9.parquet").write_bytes(b"c")
    keys = [k for _, k in plan([CITY], {"x": []}, root, "ugm", ("2021-01", "2025-01"))]
    assert "ugm/stats/change/x_2021-01_2025-01.parquet" in keys
    assert keys.index("ugm/stats/change/x_2021-01_2025-01.parquet") < keys.index("ugm/stac/catalog.json")


def test_model_files_published_when_window_set(tmp_path):
    root = files(tmp_path)
    d = root / "out/x/model_2021-01_2025-01"
    d.mkdir(parents=True)
    for n in ("growth_prob.tif", "growth_prob_h3_r9.parquet", "model.json"):
        (d / n).write_bytes(b"m")
    keys = [k for _, k in plan([CITY], {"x": []}, root, "ugm", None, ("2021-01", "2025-01"))]
    assert "ugm/x/model_2021-01_2025-01/growth_prob.tif" in keys
    assert "ugm/stats/model/x_2021-01_2025-01.parquet" in keys and "ugm/stats/model/x_2021-01_2025-01.json" in keys
    assert keys[-1] == "ugm/stac/ugm-x/collection.json"
