"""T10: proxy scores are read in our index order."""
import itertools
from pathlib import Path

import numpy as np
import pytest

import src.benchmark.zc_scores as zc_scores
from src.benchmark.zc_scores import DEFAULT_PATH, key_to_index, load_zc_scores
from src.representation import SPACE_SIZE, from_index, is_connected

needs_file = pytest.mark.skipif(not Path(DEFAULT_PATH).is_file(), reason="ZC score file not downloaded")


def test_mapping_is_a_bijection_on_all_keys():
    idx = [key_to_index(k) for k in itertools.product(range(5), repeat=6)]
    assert sorted(idx) == list(range(SPACE_SIZE))


def test_known_key_maps_to_the_expected_architecture():
    # file key (4,0,3,1,4,3): ops -> (4,1,2,0,4,2), edges 2 and 3 swapped
    assert tuple(from_index(key_to_index((4, 0, 3, 1, 4, 3)))) == (4, 1, 0, 2, 4, 2)


@needs_file
def test_spot_check_against_the_source_file():
    scores = load_zc_scores("cifar10", "nwot")
    assert scores[key_to_index((4, 0, 3, 1, 4, 3))] == pytest.approx(754.6843327648469)


@needs_file
@pytest.mark.parametrize("dataset", ["cifar10", "cifar100", "ImageNet16-120"])
def test_every_architecture_has_a_finite_score(dataset):
    for proxy in ("nwot", "synflow"):
        s = load_zc_scores(dataset, proxy)
        assert s.shape == (SPACE_SIZE,) and np.isfinite(s).all()


@needs_file
def test_lowest_accuracies_are_exactly_the_disconnected_cells():
    import ast, json
    d = json.load(open(DEFAULT_PATH))["cifar10"]
    keys = list(d)
    acc = np.array([d[k]["val_accuracy"]["score"] if isinstance(d[k]["val_accuracy"], dict)
                    else d[k]["val_accuracy"] for k in keys], float)
    idx = np.array([key_to_index(ast.literal_eval(k)) for k in keys])
    low = set(idx[np.argsort(acc)[:341]].tolist())
    disconnected = {i for i in range(SPACE_SIZE) if not is_connected(tuple(from_index(i)))}
    assert len(disconnected) == 341 and low == disconnected


def test_incomplete_nwot_uses_complete_synflow_without_mixing(tmp_path, monkeypatch):
    path = tmp_path / "proxy.json"
    path.write_text(
        '{"cifar10": {"(0,0,0,0,0,0)": {"synflow": {"score": 2.5}}}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(zc_scores, "SPACE_SIZE", 1)
    monkeypatch.setattr(zc_scores, "key_to_index", lambda _key: 0)

    scores, method = load_zc_scores("cifar10", "nwot", path, return_proxy=True)

    assert method == "synflow"
    assert scores.tolist() == [2.5]


def test_incomplete_nwot_and_synflow_fail_clearly(tmp_path, monkeypatch):
    path = tmp_path / "proxy.json"
    path.write_text('{"cifar10": {"(0,0,0,0,0,0)": {}}}', encoding="utf-8")
    monkeypatch.setattr(zc_scores, "SPACE_SIZE", 1)
    monkeypatch.setattr(zc_scores, "key_to_index", lambda _key: 0)

    with pytest.raises(ValueError, match="neither nwot nor an allowed fallback"):
        load_zc_scores("cifar10", "nwot", path)
