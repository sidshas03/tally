"""tally build | eval | serve"""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="tally")
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--derived", type=Path, default=Path("data/derived"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="derive ledger + settlement feed from raw Olist/BCB files")
    e = sub.add_parser("eval", help="train, calibrate, route, write reports/")
    e.add_argument("--out", type=Path, default=Path("reports"))
    s = sub.add_parser("serve", help="run the HTTP service")
    s.add_argument("--models", type=Path, default=Path("reports/models.pkl"))
    s.add_argument("--journal", type=Path, default=Path("tally-journal.db"))
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--demo", action="store_true", help="also serve the demo UI at /")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        from .derive import derive, save
        from .reference import MdrTable, Ptax
        save(derive(a.raw, Ptax.load(a.raw / "bcb/ptax_usd_2016_2021.json"),
                    MdrTable(a.raw / "bcb/mdr_from_2016q1.json")), a.derived)
    elif a.cmd == "eval":
        from .harness import run
        run(a.raw, a.derived, a.out)
    else:
        import uvicorn

        from .service import Engine, create_app
        app = create_app(Engine(a.raw, a.derived, a.models, a.journal), a.derived if a.demo else None)
        uvicorn.run(app, host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
