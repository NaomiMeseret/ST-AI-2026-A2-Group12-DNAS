"""Fake surrogate for tests. NOT a model of NAS-Bench-301: a deterministic hash."""
import hashlib


class FakeSurrogate:
    def __init__(self, fail_on=None, value=None):
        self.calls = 0
        self.fail_on = fail_on
        self.value = value

    def predict(self, genotype):
        self.calls += 1
        if self.fail_on is not None and self.calls == self.fail_on:
            raise RuntimeError("boom")
        if self.value is not None:
            return self.value
        h = hashlib.sha256(repr(genotype).encode()).digest()
        return 80.0 + 16.0 * int.from_bytes(h[:4], "big") / 2**32
