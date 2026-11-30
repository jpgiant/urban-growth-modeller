"""Month-range helpers."""

from __future__ import annotations

from ugm.config import City


def months_between(start: str, end: str) -> list[str]:
    """Inclusive list of YYYY-MM strings."""
    y, m = int(start[:4]), int(start[5:7])
    y1, m1 = int(end[:4]), int(end[5:7])
    out = []
    while (y, m) <= (y1, m1):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def plan_months(city: City, start: str, end: str, only_dry: bool = True) -> list[str]:
    months = months_between(start, end)
    if only_dry:
        months = [m for m in months if int(m[5:7]) in city.dry_months]
    return months


def parse_window(text: str) -> tuple[str, str]:
    """'2023-11:2024-05' -> ('2023-11', '2024-05')."""
    start, sep, end = text.partition(":")
    if not sep or len(start) != 7 or len(end) != 7:
        raise SystemExit(f"window must look like YYYY-MM:YYYY-MM, got {text!r}")
    return start, end
