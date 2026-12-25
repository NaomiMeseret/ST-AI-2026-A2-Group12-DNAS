"""JSON-lines worker for benchmark environments separate from qNEHVI."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import sys


def reset_evaluator(evaluator):
    for name in ("_cache", "_info", "_evaluated", "_objectives", "_raw"):
        value = getattr(evaluator, name, None)
        if value is not None:
            value.clear()
    for name in ("_n_calls", "_n_cache_hits"):
        if hasattr(evaluator, name):
            setattr(evaluator, name, 0)


def serve(evaluator, source, sink):
    def send(value):
        print(json.dumps(value, allow_nan=False), file=sink, flush=True)

    send({"metadata": evaluator.run_metadata})
    for line in source:
        try:
            request = json.loads(line)
            if request["action"] == "reset":
                reset_evaluator(evaluator)
                response = {"ok": True}
            elif request["action"] == "reference":
                with redirect_stdout(sys.stderr):
                    response = {"reference": evaluator._benchmark.reference()}
            elif request["action"] == "evaluate":
                with redirect_stdout(sys.stderr):
                    response = {"objectives": list(evaluator.evaluate(request["architecture"]))}
            else:
                raise ValueError("unknown worker action")
            send(response)
        except Exception as exc:
            send({"error": f"{type(exc).__name__}: {exc}"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("nasbench301", "evoxbench"), required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(args.config)
    sink = sys.stdout
    try:
        with redirect_stdout(sys.stderr):
            if args.benchmark == "nasbench301":
                from src.benchmarks.nasbench301.evaluator import NB301Evaluator
                evaluator = NB301Evaluator(model_dir=config.get("model_dir"))
            else:
                from src.algorithms.qnehvi.adapters.evoxbench_backend import make_evox_evaluator
                evaluator = make_evox_evaluator(config)
        serve(evaluator, sys.stdin, sink)
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sink, flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
