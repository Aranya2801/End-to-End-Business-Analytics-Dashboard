"""Shared fixtures. A small dataset is generated once per test session.

The env vars are set before anything from bizdash is imported, so every
module (the API and the dashboard included) points at the temporary
warehouse instead of the real one in data/.
"""

import os
from pathlib import Path
import sys
import tempfile

_TMP = Path(tempfile.mkdtemp(prefix="bizdash_test_"))
os.environ["BIZDASH_DATA_DIR"] = str(_TMP)
os.environ["BIZDASH_DB"] = str(_TMP / "warehouse.duckdb")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from bizdash.config import DB_PATH, RAW_DIR  # noqa: E402
from bizdash.generate import generate  # noqa: E402
from bizdash.warehouse import build, connect  # noqa: E402

SCALE = 0.15


@pytest.fixture(scope="session")
def truth() -> dict:
    t = generate(RAW_DIR, scale=SCALE, seed=1)
    build(RAW_DIR, DB_PATH)
    return t


@pytest.fixture
def con(truth):
    c = connect(DB_PATH)
    yield c
    c.close()
