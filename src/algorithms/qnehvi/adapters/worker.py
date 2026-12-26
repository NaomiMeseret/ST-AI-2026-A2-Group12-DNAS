"""Proxy an existing evaluator in its benchmark-specific Python environment."""
from __future__ import annotations

import atexit
import json
import subprocess


class BenchmarkWorker:
    def __init__(self, python, benchmark, config):
        self.process = subprocess.Popen(
            [python, "-m", "experiments.qnehvi.benchmark_worker", "--benchmark", benchmark,
             "--config", json.dumps(config)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1,
        )
        atexit.register(self.close)
        self.run_metadata = self._receive()["metadata"]

    def _receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("benchmark worker exited; inspect its stderr")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"benchmark worker: {response['error']}")
        return response

    def _request(self, action, **kwargs):
        self.process.stdin.write(json.dumps({"action": action, **kwargs}) + "\n")
        self.process.stdin.flush()
        return self._receive()

    def evaluate(self, candidate):
        return tuple(self._request("evaluate", architecture=list(candidate))["objectives"])

    def reset_run_state(self):
        self._request("reset")

    def reference(self):
        return self._request("reference")["reference"]

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait()
