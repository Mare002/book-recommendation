"""Command line: python -m bookrec <command>"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace

from bookrec import config
from bookrec.ingest import IngestError, ingest_source, latest_run
from bookrec.model import ModelError
from bookrec.quality import QualityError
from bookrec.storage import MissingRunError
from bookrec.storage import latest_run as latest

log = logging.getLogger("bookrec")


def cmd_download(args: argparse.Namespace) -> int:
    from bookrec.download import fetch_source

    fetch_source(config.KAGGLE, config.KAGGLE.download_path, force=args.force)
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    ingest_source(config.KAGGLE, config.raw_dir())
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    from bookrec.clean import run_clean

    run_clean(latest_run(config.raw_dir(), config.KAGGLE.name), config.clean_dir())
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from bookrec.model import Params, run_train

    overrides = {k: v for k, v in vars(args).items() if k in Params.__dataclass_fields__}
    params = replace(Params(), **{k: v for k, v in overrides.items() if v is not None})
    run_train(latest(config.clean_dir()), config.model_dir(), params)
    return 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    if not config.KAGGLE.path.exists():
        cmd_download(argparse.Namespace(force=False))
    cmd_ingest(args)
    cmd_clean(args)
    cmd_train(argparse.Namespace())
    log.info("pipeline done; start the web page with: python -m bookrec serve")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from bookrec.api import create_app

    model = latest(config.model_dir())
    uvicorn.run(create_app(model), host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bookrec", description="Book recommender")
    sub = p.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="download the Kaggle dataset zip")
    dl.add_argument("--force", action="store_true", help="download again even if present")
    dl.set_defaults(func=cmd_download)

    sub.add_parser("ingest", help="copy source files into data/raw").set_defaults(func=cmd_ingest)
    sub.add_parser("clean", help="clean data + quality checks").set_defaults(func=cmd_clean)

    tr = sub.add_parser("train", help="compute similar books for every book")
    tr.add_argument("--min-work-ratings", type=int, help="default 8")
    tr.add_argument("--min-co-raters", type=int, help="default 3")
    tr.add_argument("--shrinkage", type=float, help="default 10")
    tr.add_argument("--top-n", type=int, help="default 20")
    tr.set_defaults(func=cmd_train)

    sub.add_parser("pipeline", help="download, ingest, clean, train").set_defaults(
        func=cmd_pipeline
    )

    sv = sub.add_parser("serve", help="start the API and web page")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    try:
        return args.func(args)
    except (IngestError, QualityError, MissingRunError, ModelError) as e:
        log.error("%s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
