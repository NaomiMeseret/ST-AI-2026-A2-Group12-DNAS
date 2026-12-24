"""Network inference operation estimate for the NAS-Bench-101 CIFAR-10 network.

Counts two FLOPs per convolution/dense MAC and one comparison per max-pool
comparison. Batch normalization, ReLU, concatenation, truncation and additions
are excluded. Global average pooling is counted as H*W operations per channel.
"""
from .validity import prune


def vertex_channels(matrix, input_channels, output_channels):
    n = len(matrix)
    channels = [0] * n
    channels[0], channels[-1] = input_channels, output_channels
    if n == 2:
        return channels
    fan = sum(matrix[i][-1] for i in range(1, n - 1))
    base, extra = divmod(output_channels, fan)
    for i in range(1, n - 1):
        if matrix[i][-1]:
            channels[i] = base + int(extra > 0)
            extra = max(0, extra - 1)
    for i in range(n - 2, 0, -1):
        if not matrix[i][-1]:
            channels[i] = max(channels[j] for j in range(i + 1, n - 1) if matrix[i][j])
    return channels


def network_flops(graph, *, resolution=32, stem_channels=128, stacks=3, modules=3, classes=10):
    if min(resolution, stem_channels, stacks, modules, classes) < 1:
        raise ValueError("network dimensions must be positive")
    g = prune(graph)
    a = g.matrix
    h, c = resolution, stem_channels
    total = 2 * h * h * 3 * 3 * 3 * c
    for stack in range(stacks):
        if stack:
            h = (h + 1) // 2
            total += 3 * h * h * c  # 2x2 max pool
            c *= 2
        vc = vertex_channels(a, c, c)
        cell = 0
        for v in range(1, len(g.ops) - 1):
            if a[0][v]:
                cell += 2 * h * h * c * vc[v]
            op = g.ops[v]
            if op == "maxpool3x3":
                cell += 8 * h * h * vc[v]
            else:
                kernel = 3 if op == "conv3x3-bn-relu" else 1
                cell += 2 * h * h * kernel * kernel * vc[v] * vc[v]
        if a[0][-1]:
            cell += 2 * h * h * c * c
        total += modules * cell
    return float(total + h * h * c + 2 * c * classes)
