"""One table per city: all monthly H3 statistics stacked, with month quality from the audit."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ugm.audit import audit


def stack(tables: dict[str, pd.DataFrame], quality: pd.DataFrame) -> pd.DataFrame:
    """Concatenate monthly tables and add month_valid_pct and month_usable from the audit table."""
    df = pd.concat(
        [t.assign(month=m) for m, t in sorted(tables.items())], ignore_index=True
    )
    q = quality[["month", "valid_pct", "usable"]].rename(
        columns={"valid_pct": "month_valid_pct", "usable": "month_usable"}
    )
    df = df.merge(q, on="month", how="left")
    df["month_valid_pct"] = df["month_valid_pct"].astype("float32")
    return df.sort_values(["month", "cell_id"]).reset_index(drop=True)


def collect(city_key: str, out_root: Path, stats_root: Path, res: int = 9) -> tuple[pd.DataFrame, Path]:
    base = Path(out_root) / city_key
    tables = {
        d.name: pd.read_parquet(d / f"h3_r{res}.parquet")
        for d in sorted(p for p in base.iterdir() if p.is_dir())
        if (d / f"h3_r{res}.parquet").exists()
    }
    if not tables:
        raise SystemExit(f"no H3 tables found under {base}")
    df = stack(tables, audit(city_key, out_root, res))
    path = Path(stats_root) / "h3" / f"{city_key}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="zstd", index=False)
    return df, path
