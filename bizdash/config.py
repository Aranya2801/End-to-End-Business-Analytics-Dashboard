"""Paths and default settings shared by every module."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("BIZDASH_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
DB_PATH = Path(os.environ.get("BIZDASH_DB", DATA_DIR / "warehouse.duckdb"))
REPORTS_DIR = ROOT / "reports"
SQL_DIR = Path(__file__).resolve().parent / "sql"

START_DATE = "2022-01-01"
END_DATE = "2024-12-31"
SEED = 42
