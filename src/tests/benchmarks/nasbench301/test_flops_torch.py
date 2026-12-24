"""Cross-check count_flops against real PyTorch Conv2d/Linear hooks.

Skipped when torch is missing. NOT run in the environment this code was written in; run
it on your machine: `pytest tests/benchmarks/nasbench301/test_flops_torch.py`.
The torch network below is written from the DARTS `NetworkCIFAR` definition (no auxiliary
head), independently of flops.py.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from src.benchmarks.nasbench301 import FlopsConfig, count_flops, decode, random_architecture  # noqa: E402


class ReLUConvBN(nn.Sequential):
    def __init__(s, ci, co, k, st, p):
        super().__init__(nn.ReLU(), nn.Conv2d(ci, co, k, st, p, bias=False), nn.BatchNorm2d(co))


class FactorizedReduce(nn.Module):
    def __init__(s, ci, co):
        super().__init__()
        s.c1 = nn.Conv2d(ci, co // 2, 1, 2, 0, bias=False)
        s.c2 = nn.Conv2d(ci, co // 2, 1, 2, 0, bias=False)
        s.bn = nn.BatchNorm2d(co)

    def forward(s, x):
        x = torch.relu(x)
        return s.bn(torch.cat([s.c1(x), s.c2(x[:, :, 1:, 1:])], 1))


def dw(c, k, st, d):
    p = d * (k - 1) // 2
    return [nn.ReLU(), nn.Conv2d(c, c, k, st, p, dilation=d, groups=c, bias=False),
            nn.Conv2d(c, c, 1, 1, 0, bias=False), nn.BatchNorm2d(c)]


def make_op(name, c, stride):
    if name == "max_pool_3x3":
        return nn.MaxPool2d(3, stride, 1)
    if name == "avg_pool_3x3":
        return nn.AvgPool2d(3, stride, 1, count_include_pad=False)
    if name == "skip_connect":
        return nn.Identity() if stride == 1 else FactorizedReduce(c, c)
    k = 3 if name.endswith("3x3") else 5
    if name.startswith("sep_conv"):
        return nn.Sequential(*dw(c, k, stride, 1), *dw(c, k, 1, 1))
    return nn.Sequential(*dw(c, k, stride, 2))


class Cell(nn.Module):
    def __init__(s, pairs, cpp, cp, c, red, red_prev):
        super().__init__()
        s.pre0 = FactorizedReduce(cpp, c) if red_prev else ReLUConvBN(cpp, c, 1, 1, 0)
        s.pre1 = ReLUConvBN(cp, c, 1, 1, 0)
        s.pairs = pairs
        s.ops = nn.ModuleList(make_op(n, c, 2 if red and i < 2 else 1) for n, i in pairs)

    def forward(s, s0, s1):
        st = [s.pre0(s0), s.pre1(s1)]
        for n in range(4):
            st.append(sum(s.ops[2 * n + j](st[s.pairs[2 * n + j][1]]) for j in (0, 1)))
        return torch.cat(st[2:], 1)


class Net(nn.Module):
    def __init__(s, geno, cfg):
        super().__init__()
        cs = cfg.stem_multiplier * cfg.init_channels
        s.stem = nn.Sequential(nn.Conv2d(3, cs, 3, padding=1, bias=False), nn.BatchNorm2d(cs))
        cpp, cp, c, rp = cs, cs, cfg.init_channels, False
        reds = {cfg.layers // 3, 2 * cfg.layers // 3}
        s.cells = nn.ModuleList()
        for i in range(cfg.layers):
            red = i in reds
            if red:
                c *= 2
            s.cells.append(Cell(geno.reduce if red else geno.normal, cpp, cp, c, red, rp))
            rp, cpp, cp = red, cp, 4 * c
        s.fc = nn.Linear(cp, cfg.n_classes)

    def forward(s, x):
        s0 = s1 = s.stem(x)
        for cell in s.cells:
            s0, s1 = s1, cell(s0, s1)
        return s.fc(s1.mean((2, 3)))


def torch_macs(model, cfg):
    total = [0]

    def hook(m, i, o):
        if isinstance(m, nn.Conv2d):
            total[0] += (m.in_channels // m.groups) * m.out_channels * m.kernel_size[0] * m.kernel_size[1] * o.shape[2] * o.shape[3]
        else:
            total[0] += m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, cfg.image_size, cfg.image_size))
    for h in hs:
        h.remove()
    return total[0]


@pytest.mark.parametrize("seed", range(10))
def test_matches_torch_hooks(seed):
    cfg = FlopsConfig()
    a = random_architecture(np.random.default_rng(seed))
    assert count_flops(a, cfg) * 1_000_000 == pytest.approx(
        torch_macs(Net(decode(a), cfg), cfg), rel=1e-12, abs=1e-6
    )
