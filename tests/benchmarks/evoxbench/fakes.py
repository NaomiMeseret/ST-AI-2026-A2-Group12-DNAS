import numpy as np


class FakeC10MOP3:
    def __init__(self, fail_on_width=None):
        self.calls = 0
        self.fail_on_width = fail_on_width

    def evaluate(self, X, true_eval=False):
        self.calls += 1
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != 5:
            raise ValueError("fake expects a batch of five channel widths")
        if self.fail_on_width is not None and np.any(values == self.fail_on_width):
            raise RuntimeError("fake lookup failure")
        # Deliberately distinct columns: [validation error, parameters, FLOPs].
        result = np.column_stack((values.sum(axis=1) / 1000, values.sum(axis=1) * 17,
                                  values.sum(axis=1) * 29))
        return result
