import numpy as np

from src.selection.environmental_selection import environmental_selection
from src.selection.non_dominated_sort import fast_non_dominated_sort


def test_shared_selection_accepts_two_objective_matrix():
    values = np.asarray([[0.4, 20.0], [0.2, 40.0], [0.3, 30.0], [0.6, 10.0]])
    fronts = fast_non_dominated_sort(values)
    kept = environmental_selection(values, 3)
    assert fronts and len(kept) == 3
    assert all(values[index].shape == (2,) for index in kept)
