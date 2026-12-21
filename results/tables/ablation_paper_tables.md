# Ablation tables (paired Wilcoxon vs nsga2_repair, Holm correction within each dataset/budget/metric)

+/=/- = seeds where the full method is better / equal / worse. _ = Holm-corrected p < 0.05 (full method better); _† = p < 0.05 but the VARIANT is better.
Mutation-off pairs are compared at their own last common checkpoint (median, range shown); cache-off is compared at equal benchmark calls, not equal unique architectures.

## Hypervolume fraction at 500 queries

| Dataset        | Variant             | Compared at          | Full (mean ± std) | Variant (mean ± std) | +/=/-   | p (Holm) |
| -------------- | ------------------- | -------------------- | ----------------- | -------------------- | ------- | -------- |
| ImageNet16-120 | nsga2_crossover_off | 500 unique           | 0.9800 ± 0.0089   | 0.9810 ± 0.0094      | 13/0/17 | 1.000    |
| ImageNet16-120 | nsga2_mutation_off  | 500 (360-500) unique | 0.9799 ± 0.0089   | 0.9816 ± 0.0097      | 8/0/22  | 0.388    |
| ImageNet16-120 | nsga2_cache_off     | 500 calls            | 0.9800 ± 0.0089   | 0.9739 ± 0.0122      | 19/0/11 | 0.138    |
| ImageNet16-120 | nsga2_no_repair     | 500 unique           | 0.9800 ± 0.0089   | 0.9799 ± 0.0070      | 17/0/13 | 1.000    |
| cifar10        | nsga2_crossover_off | 500 unique           | 0.9971 ± 0.0015   | 0.9972 ± 0.0015      | 15/0/15 | 1.000    |
| cifar10        | nsga2_mutation_off  | 500 (280-500) unique | 0.9969 ± 0.0017   | 0.9967 ± 0.0032      | 12/0/18 | 1.000    |
| cifar10        | nsga2_cache_off     | 500 calls            | 0.9971 ± 0.0015   | 0.9966 ± 0.0022      | 16/0/14 | 1.000    |
| cifar10        | nsga2_no_repair     | 500 unique           | 0.9971 ± 0.0015   | 0.9968 ± 0.0018      | 19/0/11 | 1.000    |
| cifar100       | nsga2_crossover_off | 500 unique           | 0.9926 ± 0.0040   | 0.9923 ± 0.0040      | 15/0/15 | 1.000    |
| cifar100       | nsga2_mutation_off  | 500 (320-500) unique | 0.9923 ± 0.0038   | 0.9915 ± 0.0052      | 16/0/14 | 1.000    |
| cifar100       | nsga2_cache_off     | 500 calls            | 0.9926 ± 0.0040   | 0.9882 ± 0.0051      | 23/0/7  | <0.001\* |
| cifar100       | nsga2_no_repair     | 500 unique           | 0.9926 ± 0.0040   | 0.9931 ± 0.0035      | 16/0/14 | 1.000    |

## IGD (lower is better) at 500 queries

| Dataset        | Variant             | Compared at          | Full (mean ± std) | Variant (mean ± std) | +/=/-   | p (Holm) |
| -------------- | ------------------- | -------------------- | ----------------- | -------------------- | ------- | -------- |
| ImageNet16-120 | nsga2_crossover_off | 500 unique           | 0.0333 ± 0.0173   | 0.0281 ± 0.0126      | 14/0/16 | 0.710    |
| ImageNet16-120 | nsga2_mutation_off  | 500 (360-500) unique | 0.0335 ± 0.0173   | 0.0313 ± 0.0202      | 9/0/21  | 0.657    |
| ImageNet16-120 | nsga2_cache_off     | 500 calls            | 0.0333 ± 0.0173   | 0.0380 ± 0.0180      | 17/0/13 | 0.710    |
| ImageNet16-120 | nsga2_no_repair     | 500 unique           | 0.0333 ± 0.0173   | 0.0292 ± 0.0113      | 15/0/15 | 0.710    |
| cifar10        | nsga2_crossover_off | 500 unique           | 0.0170 ± 0.0099   | 0.0149 ± 0.0088      | 14/0/16 | 1.000    |
| cifar10        | nsga2_mutation_off  | 500 (280-500) unique | 0.0179 ± 0.0112   | 0.0173 ± 0.0142      | 14/0/16 | 1.000    |
| cifar10        | nsga2_cache_off     | 500 calls            | 0.0170 ± 0.0099   | 0.0200 ± 0.0118      | 21/0/9  | 0.438    |
| cifar10        | nsga2_no_repair     | 500 unique           | 0.0170 ± 0.0099   | 0.0171 ± 0.0090      | 16/0/14 | 1.000    |
| cifar100       | nsga2_crossover_off | 500 unique           | 0.0132 ± 0.0078   | 0.0134 ± 0.0086      | 15/0/15 | 1.000    |
| cifar100       | nsga2_mutation_off  | 500 (320-500) unique | 0.0138 ± 0.0078   | 0.0134 ± 0.0080      | 15/0/15 | 1.000    |
| cifar100       | nsga2_cache_off     | 500 calls            | 0.0132 ± 0.0078   | 0.0215 ± 0.0111      | 26/0/4  | <0.001\* |
| cifar100       | nsga2_no_repair     | 500 unique           | 0.0132 ± 0.0078   | 0.0115 ± 0.0046      | 10/0/20 | 0.474    |

## Hypervolume fraction at 1000 queries

| Dataset        | Variant             | Compared at           | Full (mean ± std) | Variant (mean ± std) | +/=/-   | p (Holm) |
| -------------- | ------------------- | --------------------- | ----------------- | -------------------- | ------- | -------- |
| ImageNet16-120 | nsga2_crossover_off | 1000 unique           | 0.9886 ± 0.0073   | 0.9897 ± 0.0073      | 13/0/17 | 1.000    |
| ImageNet16-120 | nsga2_mutation_off  | 740 (360-1000) unique | 0.9848 ± 0.0092   | 0.9848 ± 0.0093      | 13/0/17 | 1.000    |
| ImageNet16-120 | nsga2_cache_off     | 1000 calls            | 0.9886 ± 0.0073   | 0.9807 ± 0.0114      | 25/0/5  | 0.001\*  |
| ImageNet16-120 | nsga2_no_repair     | 1000 unique           | 0.9886 ± 0.0073   | 0.9880 ± 0.0057      | 16/0/14 | 1.000    |
| cifar10        | nsga2_crossover_off | 1000 unique           | 0.9986 ± 0.0011   | 0.9992 ± 0.0006      | 12/0/18 | 0.124    |
| cifar10        | nsga2_mutation_off  | 640 (280-1000) unique | 0.9974 ± 0.0018   | 0.9974 ± 0.0030      | 12/0/18 | 1.000    |
| cifar10        | nsga2_cache_off     | 1000 calls            | 0.9986 ± 0.0011   | 0.9980 ± 0.0018      | 18/0/12 | 0.532    |
| cifar10        | nsga2_no_repair     | 1000 unique           | 0.9986 ± 0.0011   | 0.9988 ± 0.0008      | 15/0/15 | 1.000    |
| cifar100       | nsga2_crossover_off | 1000 unique           | 0.9966 ± 0.0024   | 0.9970 ± 0.0022      | 12/0/18 | 0.880    |
| cifar100       | nsga2_mutation_off  | 700 (320-1000) unique | 0.9945 ± 0.0032   | 0.9929 ± 0.0057      | 14/0/16 | 0.880    |
| cifar100       | nsga2_cache_off     | 1000 calls            | 0.9966 ± 0.0024   | 0.9933 ± 0.0041      | 23/0/7  | 0.003\*  |
| cifar100       | nsga2_no_repair     | 1000 unique           | 0.9966 ± 0.0024   | 0.9973 ± 0.0018      | 12/0/18 | 0.662    |

## IGD (lower is better) at 1000 queries

| Dataset        | Variant             | Compared at           | Full (mean ± std) | Variant (mean ± std) | +/=/-   | p (Holm) |
| -------------- | ------------------- | --------------------- | ----------------- | -------------------- | ------- | -------- |
| ImageNet16-120 | nsga2_crossover_off | 1000 unique           | 0.0197 ± 0.0124   | 0.0196 ± 0.0137      | 12/0/18 | 1.000    |
| ImageNet16-120 | nsga2_mutation_off  | 740 (360-1000) unique | 0.0268 ± 0.0170   | 0.0274 ± 0.0220      | 12/0/18 | 1.000    |
| ImageNet16-120 | nsga2_cache_off     | 1000 calls            | 0.0197 ± 0.0124   | 0.0282 ± 0.0164      | 21/0/9  | 0.037\*  |
| ImageNet16-120 | nsga2_no_repair     | 1000 unique           | 0.0197 ± 0.0124   | 0.0222 ± 0.0128      | 17/0/13 | 1.000    |
| cifar10        | nsga2_crossover_off | 1000 unique           | 0.0119 ± 0.0102   | 0.0059 ± 0.0043      | 11/0/19 | 0.022\*† |
| cifar10        | nsga2_mutation_off  | 640 (280-1000) unique | 0.0152 ± 0.0106   | 0.0148 ± 0.0141      | 13/0/17 | 0.954    |
| cifar10        | nsga2_cache_off     | 1000 calls            | 0.0119 ± 0.0102   | 0.0120 ± 0.0100      | 15/0/15 | 0.984    |
| cifar10        | nsga2_no_repair     | 1000 unique           | 0.0119 ± 0.0102   | 0.0086 ± 0.0049      | 14/0/16 | 0.686    |
| cifar100       | nsga2_crossover_off | 1000 unique           | 0.0068 ± 0.0022   | 0.0059 ± 0.0022      | 11/0/19 | 0.438    |
| cifar100       | nsga2_mutation_off  | 700 (320-1000) unique | 0.0115 ± 0.0083   | 0.0107 ± 0.0073      | 14/0/16 | 0.641    |
| cifar100       | nsga2_cache_off     | 1000 calls            | 0.0068 ± 0.0022   | 0.0134 ± 0.0088      | 26/0/4  | <0.001\* |
| cifar100       | nsga2_no_repair     | 1000 unique           | 0.0068 ± 0.0022   | 0.0062 ± 0.0017      | 12/0/18 | 0.637    |
