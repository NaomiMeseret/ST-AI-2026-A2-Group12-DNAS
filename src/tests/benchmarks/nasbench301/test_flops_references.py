"""Independent MFLOPs references from published DARTS genotypes.

Reference counter: THOP 0.1.1.post2209072238, using the DARTS NetworkCIFAR-shaped
test network and custom zero handlers for BatchNorm/ReLU/pooling so only Conv2d and
Linear are counted.
The genotypes below are DARTS_V1 and DARTS_V2 from the official quark0/darts
`cnn/genotypes.py` source. One MAC is one FLOP; outputs are converted to MFLOPs.
"""
import pytest

torch = pytest.importorskip("torch")
thop = pytest.importorskip("thop")

from src.benchmarks.nasbench301 import FlopsConfig, Genotype, count_flops, encode
from src.tests.benchmarks.nasbench301.test_flops_torch import Net


DARTS_V1 = Genotype(
    normal=[("sep_conv_3x3", 1), ("sep_conv_3x3", 0), ("skip_connect", 0),
            ("sep_conv_3x3", 1), ("skip_connect", 0), ("sep_conv_3x3", 1),
            ("sep_conv_3x3", 0), ("skip_connect", 2)],
    normal_concat=[2, 3, 4, 5],
    reduce=[("max_pool_3x3", 0), ("max_pool_3x3", 1), ("skip_connect", 2),
            ("max_pool_3x3", 0), ("max_pool_3x3", 0), ("skip_connect", 2),
            ("skip_connect", 2), ("avg_pool_3x3", 0)],
    reduce_concat=[2, 3, 4, 5],
)

DARTS_V2 = Genotype(
    normal=[("sep_conv_3x3", 0), ("sep_conv_3x3", 1), ("sep_conv_3x3", 0),
            ("sep_conv_3x3", 1), ("sep_conv_3x3", 1), ("skip_connect", 0),
            ("skip_connect", 0), ("dil_conv_3x3", 2)],
    normal_concat=[2, 3, 4, 5],
    reduce=[("max_pool_3x3", 0), ("max_pool_3x3", 1), ("skip_connect", 2),
            ("max_pool_3x3", 1), ("max_pool_3x3", 0), ("skip_connect", 2),
            ("skip_connect", 2), ("max_pool_3x3", 1)],
    reduce_concat=[2, 3, 4, 5],
)

EXPECTED_MFLOPS = {
    "DARTS_V1": 152.441856,
    "DARTS_V2": 159.765504,
}


def _ignore_pooling(module, _inputs, _output):
    module.total_ops += 0


def _ignore_non_objective(module, _inputs, _output):
    module.total_ops += 0


@pytest.mark.parametrize("name,genotype", [("DARTS_V1", DARTS_V1), ("DARTS_V2", DARTS_V2)])
def test_published_darts_genotype_matches_thop_reference(name, genotype):
    config = FlopsConfig()
    arch = encode(genotype)
    net = Net(genotype, config)
    raw_macs, _params = thop.profile(
        net,
        inputs=(torch.zeros(1, config.in_channels, config.image_size, config.image_size),),
        custom_ops={torch.nn.MaxPool2d: _ignore_pooling,
                    torch.nn.AvgPool2d: _ignore_pooling,
                    torch.nn.BatchNorm2d: _ignore_non_objective,
                    torch.nn.ReLU: _ignore_non_objective},
        verbose=False,
    )
    reference_mflops = raw_macs / 1_000_000.0
    implementation_mflops = count_flops(arch, config)
    expected = EXPECTED_MFLOPS[name]
    assert reference_mflops == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert implementation_mflops == pytest.approx(reference_mflops, rel=1e-12, abs=1e-12)
