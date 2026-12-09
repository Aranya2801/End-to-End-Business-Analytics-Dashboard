"""Command line entry point.

    python -m bizdash setup         # generate data + build the warehouse
    python -m bizdash generate --scale 0.5
    python -m bizdash build
    python -m bizdash experiments --seeds 1
"""

from __future__ import annotations

import argparse
import json
import sys

from bizdash.config import DB_PATH, RAW_DIR, SEED


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="bizdash")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write synthetic parquet files to data/raw")
    g.add_argument("--scale", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=SEED)
    sub.add_parser("build", help="load data/raw into data/warehouse.duckdb")
    s = sub.add_parser("setup", help="generate + build")
    s.add_argument("--scale", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=SEED)
    e = sub.add_parser("experiments", help="run every experiment and write reports/")
    e.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args(argv)

    if a.cmd in ("generate", "setup"):
        from bizdash.generate import generate

        t = generate(RAW_DIR, a.scale, a.seed)
        print("generated", json.dumps(t["counts"]))
    if a.cmd in ("build", "setup"):
        from bizdash.warehouse import build

        print("built", build(RAW_DIR, DB_PATH))
    if a.cmd == "experiments":
        from experiments import run_all

        sys.argv = ["run_all", "--seeds", str(a.seeds)]
        run_all.main()


if __name__ == "__main__":
    main()
