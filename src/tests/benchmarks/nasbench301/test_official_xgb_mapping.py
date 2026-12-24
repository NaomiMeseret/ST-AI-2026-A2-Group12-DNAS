import numpy as np

from src.benchmarks.nasbench301 import decode, random_architecture
from src.benchmarks.nasbench301.surrogate import OfficialSurrogate


def test_xgb_adapter_genotype_mapping_emits_official_keys_and_values():
    genotype = decode(random_architecture(np.random.default_rng(17)))
    config = OfficialSurrogate._genotype_to_config(genotype)

    edge_keys = [key for key in config if ":edge_" in key]
    input_keys = [key for key in config if ":inputs_node_" in key]
    assert len(edge_keys) == 16
    assert len(input_keys) == 6
    assert all(config[key] in ("max_pool_3x3", "avg_pool_3x3", "skip_connect",
                               "sep_conv_3x3", "sep_conv_5x5", "dil_conv_3x3",
                               "dil_conv_5x5") for key in edge_keys)
    assert all(config[key].count("_") == 1 for key in input_keys)
