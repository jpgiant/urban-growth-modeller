from ugm.config import get_city
from ugm.flow import is_done
from ugm.months import months_between, plan_months


def test_months_between_crosses_year():
    assert months_between("2023-11", "2024-02") == ["2023-11", "2023-12", "2024-01", "2024-02"]
    assert months_between("2024-05", "2024-05") == ["2024-05"]


def test_plan_months_dry_filter():
    mumbai = get_city("mumbai")
    assert plan_months(mumbai, "2024-05", "2024-11") == ["2024-05", "2024-11"]
    assert "2024-06" in plan_months(mumbai, "2024-05", "2024-11", only_dry=False)


def test_backfill_range_has_fourteen_months():
    months = plan_months(get_city("mumbai"), "2023-11", "2025-05")
    assert len(months) == 14
    assert months[0] == "2023-11" and months[-1] == "2025-05"


def test_is_done(tmp_path):
    d = tmp_path / "mumbai" / "2024-01"
    d.mkdir(parents=True)
    assert not is_done(tmp_path, "mumbai", "2024-01")
    (d / "builtup.tif").write_bytes(b"")
    (d / "h3_r9.parquet").write_bytes(b"")
    assert is_done(tmp_path, "mumbai", "2024-01")


def test_parse_window():
    from ugm.months import parse_window

    assert parse_window("2023-11:2024-05") == ("2023-11", "2024-05")
