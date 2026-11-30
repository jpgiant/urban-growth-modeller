"""Prefect flow that runs the monthly pipeline over a range of months."""

from __future__ import annotations

import time
from pathlib import Path

from prefect import flow, task

from ugm.cli import run
from ugm.config import get_city
from ugm.months import plan_months


def is_done(out_root: Path, city_key: str, month: str, res: int = 9) -> bool:
    d = out_root / city_key / month
    return (d / "builtup.tif").exists() and (d / f"h3_r{res}.parquet").exists()


@task(name="process-month", retries=2, retry_delay_seconds=120, log_prints=True)
def process_month(city_key: str, month: str, out_root: str, lite: bool = True) -> str:
    root = Path(out_root)
    if is_done(root, city_key, month):
        print(f"{city_key} {month}: outputs exist, skipped")
        return "skipped"
    run(city_key, month, root, lite=lite, with_stats=True)
    return "done"


@flow(name="ugm-backfill", log_prints=True)
def backfill(
    city: str,
    start: str,
    end: str,
    out_root: str,
    only_dry: bool = True,
    lite: bool = True,
) -> dict:
    """Months run one after another; a failed month is reported and the rest continue."""
    t0 = time.time()
    months = plan_months(get_city(city), start, end, only_dry)
    print(f"{city}: {len(months)} months, {months[0]} to {months[-1]}")
    result = {"done": [], "skipped": [], "failed": []}
    for month in months:
        state = process_month(city, month, out_root, lite, return_state=True)
        if state.is_completed():
            result[state.result()].append(month)
        else:
            result["failed"].append(month)
            print(f"{city} {month}: failed after retries")
    print(
        f"finished in {(time.time() - t0) / 60:.0f} min: {len(result['done'])} done, "
        f"{len(result['skipped'])} skipped, {len(result['failed'])} failed {result['failed']}"
    )
    return result
