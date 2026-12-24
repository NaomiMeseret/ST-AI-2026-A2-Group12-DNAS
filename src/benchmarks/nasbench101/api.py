"""Lazy access to the official NAS-Bench-101 API."""
from pathlib import Path
import struct
import atexit
import json
import os
import subprocess


def load_api(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"NAS-Bench-101 dataset not found: {path}")
    # TFRecord starts with an eight-byte length and four-byte length checksum.
    with path.open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12 or struct.unpack("<Q", header[:8])[0] > path.stat().st_size - 16:
            raise ValueError(f"Invalid or truncated TFRecord header: {path}")
    if os.environ.get("NASBENCH101_PYTHON"):
        bridge = ApiBridge(os.environ["NASBENCH101_PYTHON"], path)
        return bridge, lambda matrix, ops: {"matrix": matrix.tolist(), "ops": ops}
    try:
        from nasbench import api
    except ImportError as exc:
        raise RuntimeError("Official nasbench and a compatible TensorFlow environment are required") from exc
    try:
        return api.NASBench(str(path)), api.ModelSpec
    except Exception as exc:
        raise RuntimeError(f"Could not initialize NAS-Bench-101 from {path}: {exc}") from exc


class ApiBridge:
    """Keep one official API instance alive in a compatible Python environment."""
    def __init__(self, python, path):
        worker = Path(__file__).with_name("api_worker.py")
        self.process = subprocess.Popen(
            [python, str(worker), str(path)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        atexit.register(self.close)
        startup = self._receive()
        self.environment = startup.get("environment", {})

    def _receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("NAS-Bench-101 API worker exited; inspect its stderr")
        data = json.loads(line)
        if "error" in data:
            raise RuntimeError("NAS-Bench-101 API worker: " + data["error"])
        return data

    def _request(self, spec, action):
        self.process.stdin.write(json.dumps(dict(spec, action=action)) + "\n")
        self.process.stdin.flush()
        return self._receive()

    def is_valid(self, spec):
        return self._request(spec, "valid")["valid"]

    def hash_spec(self, spec):
        return self._request(spec, "hash")["hash"]

    def iter_records(self, limit=None):
        """Stream official fixed records and epoch-108 validation repeats."""
        if limit is not None and (not isinstance(limit, int) or limit < 0):
            raise ValueError("limit must be a non-negative integer or None")
        self.process.stdin.write(json.dumps({"action": "enumerate", "limit": limit}) + "\n")
        self.process.stdin.flush()
        while True:
            record = self._receive()
            if record.get("done"):
                return
            yield record

    def get_metrics_from_spec(self, spec):
        result = self._request(spec, "metrics")
        return {"trainable_parameters": result["parameters"]}, {
            108: [{"final_validation_accuracy": v} for v in result["validation"]]
        }

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            self.process.terminate()
            self.process.wait()
