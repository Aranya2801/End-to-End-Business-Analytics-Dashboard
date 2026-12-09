"""Load the raw parquet files into a single DuckDB file and create the views."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from bizdash.config import DB_PATH, RAW_DIR, SQL_DIR

TABLES = ["customers", "orders", "order_items", "products", "marketing_spend", "calendar_events"]


def build(raw_dir: Path = RAW_DIR, db_path: Path = DB_PATH) -> Path:
    missing = [t for t in TABLES if not (raw_dir / f"{t}.parquet").exists()]
    if missing:
        raise FileNotFoundError(
            f"missing {missing} in {raw_dir}; run `python -m bizdash generate` first")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    try:
        for t in TABLES:
            src = (raw_dir / f"{t}.parquet").as_posix()
            con.execute(f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{src}')")
        # dates arrive as timestamps from pandas; the analysis works on days
        for t, col in [("customers", "signup_date"), ("orders", "order_date"),
                       ("marketing_spend", "date"), ("calendar_events", "date")]:
            con.execute(f"ALTER TABLE {t} ALTER {col} TYPE DATE")
        con.execute((SQL_DIR / "views.sql").read_text())
    finally:
        con.close()
    return db_path


def connect(db_path: Path = DB_PATH, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    if not Path(db_path).exists():
        raise FileNotFoundError(f"{db_path} not found; run `python -m bizdash build` first")
    return duckdb.connect(str(db_path), read_only=read_only)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW_DIR)
    ap.add_argument("--db", type=Path, default=DB_PATH)
    a = ap.parse_args()
    print(f"built {build(a.raw, a.db)}")


if __name__ == "__main__":
    main()
