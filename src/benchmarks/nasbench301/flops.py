"""Analytic FLOPs of a DARTS network for a fixed configuration (task A.4).

One multiply-accumulate (MAC) is one FLOP. The evaluator-facing total is reported in
MFLOPs (one million MACs), matching NAS-Bench-201. Counts include Conv2d (grouped /
dilated included) and Linear layers of the DARTS `NetworkCIFAR` built from the decoded
genotype. Reduction cells sit at layers
// 3 and 2 * layers // 3; in a reduction cell, operations reading cell inputs 0 or 1 use
stride 2. The cell input preprocessing, the stem and the classifier are included.

Two implementations are provided so they can be tested against each other:
    count_flops(x)       MFLOPs, used by the evaluator (cached per encoding)
    layer_table(x)       explicit list of every counted layer with its raw MAC count
The table is also the reference for the optional torch cross-check
(tests/benchmarks/nasbench301/test_flops_torch.py).
"""
from __future__ import annotations

from functools import lru_cache

from .config import DEFAULT_FLOPS, FlopsConfig
from .decoding import Genotype, decode
from .encoding import N_NODES, OPS, as_arch


def _op_layers(op: str, c: int, stride: int, h_out: int) -> list[tuple]:
    """Counted layers of one operation as (kind, c_in, c_out, kernel, groups, h_out)."""
    if op in ("max_pool_3x3", "avg_pool_3x3"):
        return []
    if op == "skip_connect":
        if stride == 1:
            return []
        # FactorizedReduce: two 1x1 stride-2 convs, c -> c/2 each
        return [("conv", c, c // 2, 1, 1, h_out), ("conv", c, c // 2, 1, 1, h_out)]
    k = 3 if op.endswith("3x3") else 5
    if op.startswith("sep_conv"):
        return [
            ("conv", c, c, k, c, h_out), ("conv", c, c, 1, 1, h_out),   # stride s
            ("conv", c, c, k, c, h_out), ("conv", c, c, 1, 1, h_out),   # stride 1
        ]
    if op.startswith("dil_conv"):
        return [("conv", c, c, k, c, h_out), ("conv", c, c, 1, 1, h_out)]
    raise ValueError(f"unknown operation {op!r}")


def layer_table(x, config: FlopsConfig = DEFAULT_FLOPS) -> list[dict]:
    """Every counted layer: name, kind, shapes and MACs."""
    geno: Genotype = decode(as_arch(x))
    c_stem = config.stem_multiplier * config.init_channels
    h = config.image_size
    rows: list[dict] = []

    def add(name, kind, c_in, c_out, k, groups, h_out):
        macs = (c_in // groups) * c_out * k * k * h_out * h_out
        rows.append(dict(name=name, kind=kind, c_in=c_in, c_out=c_out, kernel=k,
                         groups=groups, h_out=h_out, macs=macs))

    add("stem", "conv", config.in_channels, c_stem, 3, 1, h)
    c_pp, c_p, c_cur = c_stem, c_stem, config.init_channels
    reduction_prev = False
    red_layers = {config.layers // 3, 2 * config.layers // 3}
    h_pp = h_p = h
    for i in range(config.layers):
        reduction = i in red_layers
        if reduction:
            c_cur *= 2
        h_out = h_p // 2 if reduction else h_p
        pairs = geno.reduce if reduction else geno.normal
        # preprocess0 / preprocess1
        if reduction_prev:
            add(f"cell{i}.pre0.fr0", "conv", c_pp, c_cur // 2, 1, 1, h_pp // 2)
            add(f"cell{i}.pre0.fr1", "conv", c_pp, c_cur // 2, 1, 1, h_pp // 2)
            h_in0 = h_pp // 2
        else:
            add(f"cell{i}.pre0", "conv", c_pp, c_cur, 1, 1, h_pp)
            h_in0 = h_pp
        add(f"cell{i}.pre1", "conv", c_p, c_cur, 1, 1, h_p)
        for node in range(N_NODES):
            for j in (0, 1):
                op, inp = pairs[2 * node + j]
                stride = 2 if reduction and inp < 2 else 1
                # spatial size of the state this edge reads, then of its output
                h_state = (h_in0 if inp == 0 else h_p) if inp < 2 else h_out
                h_edge = h_state // stride
                if h_edge != h_out:
                    raise AssertionError("edge output size mismatch")
                for n, (kind, ci, co, k, g, ho) in enumerate(_op_layers(op, c_cur, stride, h_edge)):
                    add(f"cell{i}.n{node}.e{j}.{op}.{n}", kind, ci, co, k, g, ho)
        c_pp, c_p = c_p, N_NODES * c_cur
        h_pp, h_p = h_p, h_out
        reduction_prev = reduction
    rows.append(dict(name="classifier", kind="linear", c_in=c_p, c_out=config.n_classes,
                     kernel=1, groups=1, h_out=1, macs=c_p * config.n_classes))
    return rows


@lru_cache(maxsize=None)
def _count_cached(arch: tuple, config: FlopsConfig) -> int:
    return sum(r["macs"] for r in layer_table(arch, config))


def count_flops(x, config: FlopsConfig = DEFAULT_FLOPS) -> float:
    """Return millions of one-MAC FLOPs for the decoded network (MFLOPs)."""
    return float(_count_cached(as_arch(x), config) / 1_000_000.0)


def per_op_flops(op: str, c: int, stride: int, h_out: int) -> int:
    """MACs of a single operation, closed form (used to cross-check layer_table)."""
    k = 3 if op.endswith("3x3") else 5 if op.endswith("5x5") else 0
    hw = h_out * h_out
    if op in ("max_pool_3x3", "avg_pool_3x3"):
        return 0
    if op == "skip_connect":
        return 0 if stride == 1 else c * c * hw
    if op.startswith("sep_conv"):
        return 2 * (k * k * c * hw + c * c * hw)
    if op.startswith("dil_conv"):
        return k * k * c * hw + c * c * hw
    raise ValueError(op)


assert len(OPS) == 7
