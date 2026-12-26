"""Official API bridge. Run with the Python interpreter supporting NAS-Bench-101."""
import contextlib
from importlib.metadata import PackageNotFoundError, distribution, version
import json
import os
import platform
import sys


def reply(data):
    output = sys.__stdout__ or sys.stdout
    output.write(json.dumps(data, allow_nan=False) + "\n")
    output.flush()


def load_official_api():
    """Import Google's API with query-only aliases for TensorFlow 2."""
    try:
        tf_version = version("tensorflow")
    except PackageNotFoundError:
        tf_version = ""

    if tf_version.split(".", 1)[0] == "2":
        # NAS-Bench-101's generated protobuf code predates the current C++
        # descriptor checks. Keep this setting local to the worker process.
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

    import tensorflow as tf

    if tf.__version__.split(".", 1)[0] == "2":
        # The archived API uses these TensorFlow 1 names while loading/querying
        # records. Do not change TensorFlow's installation or project globals.
        tf.train = tf.compat.v1.train
        tf.python_io = tf.compat.v1.io
        tf.logging = tf.compat.v1.logging

    from nasbench import api
    return api


def environment_info():
    packages = {}
    for name in ("numpy", "tensorflow", "nasbench", "protobuf"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "NR"
    source_revision = None
    try:
        direct_url = distribution("nasbench").read_text("direct_url.json")
        if direct_url:
            source_revision = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
    except (PackageNotFoundError, json.JSONDecodeError):
        pass
    return {
        "python": platform.python_version(),
        "platform": platform.machine(),
        "packages": packages,
        "nasbench_source_revision": source_revision or "NR",
    }


def main():
    try:
        with contextlib.redirect_stdout(sys.stderr):
            api = load_official_api()
            benchmark = api.NASBench(sys.argv[1])
        reply({"ok": True, "environment": environment_info()})
    except Exception as exc:
        reply({"error": str(exc)})
        return
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if request["action"] == "enumerate":
                    limit = request.get("limit")
                    for index, (official_hash, fixed) in enumerate(benchmark.fixed_statistics.items()):
                        if limit is not None and index >= limit:
                            break
                        matrix = fixed["module_adjacency"]
                        ops = fixed["module_operations"]
                        record_spec = api.ModelSpec(matrix=matrix, ops=ops)
                        computed_hash = record_spec.hash_spec(benchmark.config["available_ops"])
                        repeats = benchmark.computed_statistics[official_hash].get(108, [])
                        reply({
                            "official_hash": official_hash,
                            "api_hash": computed_hash,
                            "matrix": matrix.tolist(),
                            "ops": ops,
                            "official_valid": bool(benchmark.is_valid(record_spec)),
                            "validation_repeats": [
                                float(r["final_validation_accuracy"]) for r in repeats
                            ],
                        })
                    reply({"done": True})
                    continue
                else:
                    spec = api.ModelSpec(matrix=request["matrix"], ops=request["ops"])
                    if request["action"] == "valid":
                        result = {"valid": bool(benchmark.is_valid(spec))}
                    elif request["action"] == "hash":
                        result = {"hash": spec.hash_spec(benchmark.config["available_ops"])}
                    else:
                        fixed, computed = benchmark.get_metrics_from_spec(spec)
                        result = {
                            "parameters": int(fixed["trainable_parameters"]),
                            "validation": [float(r["final_validation_accuracy"])
                                           for r in computed.get(108, [])],
                        }
            reply(result)
        except Exception as exc:
            reply({"error": str(exc)})


if __name__ == "__main__":
    main()
