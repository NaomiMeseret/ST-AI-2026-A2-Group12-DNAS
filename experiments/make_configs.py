"""Write the 28 revision configs to configs/revision/<dataset>/<method>.json (owner: Mahi).

NSGA-II variants, RS and REA copy Rahel's existing configs, so their settings
stay identical; only the dataset and the output folder change.
    python -m experiments.make_configs
"""
import json
from pathlib import Path

DATASETS = ("cifar10", "cifar100", "ImageNet16-120")
SEEDS = list(range(30))
COMMON = {"seeds": SEEDS, "mu": 40, "max_unique": 1000, "max_proposals": 10000,
          "pm": 1 / 6, "repair_enabled": True, "cache_enabled": True, "mutation_enabled": True}
FROM_FILE = {
    "nsga2_repair": "configs/nsga2_repair.json",
    "nsga2_no_repair": "configs/nsga2_no_repair.json",
    "nsga2_mutation_off": "configs/nsga2_mutation_off_repair.json",
    "nsga2_crossover_off": "configs/nsga2_crossover_off.json",
    "nsga2_cache_off": "configs/nsga2_cache_off.json",
    "random_search": "configs/random_search.json",
    "rea": "configs/rea.json",
}
INLINE = {
    "moead": {**COMMON, "variant": "moead"},
    "zc_rank": {**COMMON, "variant": "zc_rank", "n_scored": 5000, "proxy": "nwot"},
}


def write(dataset, method, cfg):
    cfg = {**cfg, "dataset": dataset, "output_dir": f"results/raw/{dataset}/{method}"}
    path = Path("configs/revision") / dataset / f"{method}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n")


def main():
    n = 0
    for ds in DATASETS:
        for method, src in FROM_FILE.items():
            write(ds, method, json.loads(Path(src).read_text())); n += 1
        for method, cfg in INLINE.items():
            write(ds, method, cfg); n += 1
    write("cifar10", "nsga2_diversity", json.loads(Path("configs/nsga2_diversity.json").read_text())); n += 1
    print(f"wrote {n} configs")


if __name__ == "__main__":
    main()
