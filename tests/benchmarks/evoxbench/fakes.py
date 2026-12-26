import numpy as np


class FakeC10MOP3:
    def __init__(self, fail_on_index=None):
        self.calls = 0
        self.fail_on_index = fail_on_index

    def evaluate(self, X, true_eval=False, normalized_objectives=True):
        self.calls += 1
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != 5:
            raise ValueError("fake expects a batch of five categorical indices")
        if np.any((values < 0) | (values > 7)):
            raise ValueError("fake expects categorical indices in 0..7")
        if self.fail_on_index is not None and np.any(values == self.fail_on_index):
            raise RuntimeError("fake lookup failure")
        # Deliberately distinct columns: [error percent, parameters M, FLOPs M].
        total = values.sum(axis=1)
        result = np.column_stack((total + 2, total * 0.204, total * 0.348))
        return result
