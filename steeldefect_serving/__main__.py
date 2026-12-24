"""The serving commands.

    python -m steeldefect_serving serve --model DIR [--host 127.0.0.1] [--port 8000]
    python -m steeldefect_serving predict --model DIR --input IMAGES --output predictions.csv
    python -m steeldefect_serving package-ci --output DIR       # needs torch, timm, onnx
    python -m steeldefect_serving smoke --url http://127.0.0.1:8000 --model DIR [--threads N]
    python -m steeldefect_serving check-freeze --freeze FREEZE.txt --lock requirements-lock.txt

``--model`` defaults to ``STEELDEFECT_MODEL_DIR``; the intra-op threads to
``STEELDEFECT_SERVING_THREADS``, else the cores available to the process. ``serve`` runs one
uvicorn worker, scores ``--concurrency`` requests at a time with ``--queue`` more waiting, and
answers 503 to a request beyond them; uvicorn's ``--limit-concurrency`` (open connections, the
health checks' among them) is a wider safety net.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _config(threads):
    from steeldefect_serving.runtime import SessionConfig

    return SessionConfig(intra_op_threads=threads) if threads else \
        SessionConfig.from_environment()


def _model(args):
    from steeldefect_serving.runtime import ServedModel

    if not args.model:
        sys.exit("no model folder: pass --model or set STEELDEFECT_MODEL_DIR")
    return ServedModel.load(args.model, _config(args.threads))


def serve(args) -> int:
    import uvicorn

    from steeldefect_serving.app import configure_logging, create_app, log_event

    configure_logging()
    model = _model(args)
    app = create_app(model, args.concurrency, args.queue)
    log_event({"event": "started", "model_id": model.model_id, "session": model.config.as_dict(),
               "concurrency": args.concurrency, "queue": args.queue,
               "limit_concurrency": args.limit_concurrency,
               "reference_check_passed": model.reference_check["passed"]})
    uvicorn.run(app, host=args.host, port=args.port, workers=1,
                limit_concurrency=args.limit_concurrency, access_log=False,
                log_level="warning", server_header=False)
    return 0


def predict(args) -> int:
    from steeldefect_serving.batch import predict_folder

    counts = predict_folder(_model(args), args.input, args.output)
    print(json.dumps(counts))
    return 0


def package_ci(args) -> int:
    from steeldefect_serving.ci_model import package_ci as package

    model = package(args.output, seed=args.seed, heads=args.heads)
    print(json.dumps({"model_id": model.model_id, "reference_check": model.reference_check}))
    return 0


def smoke(args) -> int:
    from steeldefect_serving.smoke import check_service

    print(json.dumps(check_service(args.url, args.model, args.threads, args.timeout), indent=2))
    return 0


def check_freeze(args) -> int:
    from steeldefect_serving.smoke import check_freeze as compare

    with open(args.freeze, encoding="utf-8") as fh:
        freeze = fh.read()
    with open(args.lock, encoding="utf-8") as fh:
        lock = fh.read()
    problems = compare(freeze, lock)
    for line in problems:
        print(f"not in the lock at this version: {line}")
    print(f"{len(freeze.splitlines())} packages installed, {len(problems)} outside the lock")
    return 1 if problems else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m steeldefect_serving",
                                     description="Serve the perception model exported to ONNX.")
    sub = parser.add_subparsers(dest="command", required=True)
    model_dir = os.environ.get("STEELDEFECT_MODEL_DIR")

    p = sub.add_parser("serve", help="the local inference API")
    p.add_argument("--model", default=model_dir)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--queue", type=int, default=8)
    p.add_argument("--limit-concurrency", type=int, default=64)
    p.set_defaults(run=serve)

    p = sub.add_parser("predict", help="score a folder of images into a CSV file")
    p.add_argument("--model", default=model_dir)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--threads", type=int, default=None)
    p.set_defaults(run=predict)

    p = sub.add_parser("package-ci", help="package the CI's stand-in model")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--heads", default="six", choices=("six", "binary", "four"))
    p.set_defaults(run=package_ci)

    p = sub.add_parser("smoke", help="check a running service against its model folder")
    p.add_argument("--url", required=True)
    p.add_argument("--model", default=model_dir)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--timeout", type=float, default=180)
    p.set_defaults(run=smoke)

    p = sub.add_parser("check-freeze", help="pip freeze against requirements-lock.txt")
    p.add_argument("--freeze", required=True)
    p.add_argument("--lock", required=True)
    p.set_defaults(run=check_freeze)

    args = parser.parse_args(argv)
    from steeldefect_serving.runtime import ModelRefused

    try:
        return args.run(args)
    except ModelRefused as exc:
        sys.exit(f"refused: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
