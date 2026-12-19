# ZC-Rank: proxy scores and architecture mapping

Source: NAS-Bench-Suite-Zero (Krishnakumar et al., NeurIPS 2022 Datasets and
Benchmarks), file `zc_nasbench201.json` from https://github.com/automl/naslib/tree/zerocost.
Proxy: NASWOT (`nwot`). SynFlow (`synflow`) is also present and is the fallback.
The file is not committed (`data/zc_scores/*.json` is ignored); download it as
described in `docs/reproduction.md`. Proxy cost is outside the query budget.

The file identifies architectures with NASLib's own six-number encoding, so it
is converted to ours in `src/benchmark/zc_scores.py`:

- Operations: file code (0,1,2,3,4) -> our code (1,0,3,2,4).
- Edges: our position j takes file position (0,1,3,2,4,5)[j]
  (the file lists 0>3 before 1>2).

Evidence (CIFAR-10 records of the same file, checked against NAS-Bench-201):

1. FLOPs cost per operation separates 1x1 convolution, 3x3 convolution and
   pooling (file code 2 costs 37.1, code 3 costs 5.7, code 4 costs 2.6; our
   codes 3, 2 and 4 cost 36.7, 5.2 and 1.3).
2. Skip versus zero is decided by accuracy: Spearman 0.81 with the mapping
   above against 0.50 with them swapped.
3. The 341 lowest-accuracy architectures in the file are exactly the 341
   disconnected cells, with 0 mismatches.
4. The edge order is the forward one, not its mirror image. Connectivity
   cannot separate them, so the file's `val_accuracy` was compared with the
   benchmark's 200-epoch validation accuracy for 300 random architectures:
   98% within 1 point for the forward order against 79% for the reversed order.
   The file's values come from a different trial average, so exact equality is
   not expected.
5. The mapping is a bijection on all 15,625 keys (`tests/test_zc_scores.py`).

Limitations: the NASLib FLOPs definition differs slightly from the benchmark's
(it adds a small constant per convolution and counts pooling), so the file's
FLOPs are not used anywhere except this check.
