"""Run NSGA-II for every seed of one config (owner: Mahi).

From the repo root:
    python -m experiments.run_nsga2 --config configs/nsga2_main.json
    python -m experiments.run_nsga2 --config configs/nsga2_main.json --seeds 0 1 --out results/pilot/main
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from nas_201_api import NASBench201API

from src.benchmark import Evaluator
from src.benchmark.architecture import arch_to_benchmark_string
from src.representation import make_rngs
from src.runlog import read_evaluation_history, write_evaluation_sidecar
from src.search import run_nsga2

# Config fields listed in docs/interfaces.md Section 7 (seed is added per run).
CONFIG_KEYS = ("variant", "mu", "lam", "max_generations", "max_unique",
               "max_proposals", "pc", "pm", "mutation_enabled",
               "genotype_aware_selection", "repair_enabled", "cache_enabled")
# Keys older configs do not have: the main protocol uses repair and caching.
DEFAULTS_IF_MISSING = {"genotype_aware_selection": False, "repair_enabled": True,
                       "cache_enabled": True}

# continue through the original search entry point without changing their logs.
PHASE3_CONFIG_KEYS = ("hash_dedup", "class_wrapper", "cdp_enabled", "latency_cap",
                      "representative_rule", "mutate_attempt_limit",
                      "mutation_operator", "retain_proposal_encoding",
                      "constraint_method", "penalty_weight",
                      "moaco_enabled", "moaco_alpha", "moaco_beta", "moaco_tau0",
                      "moaco_rho", "moaco_tau_min", "moaco_gamma",
                      "mopso_enabled", "mopso_inertia", "mopso_cognitive",
                      "mopso_social", "mopso_velocity_limit", "randinject_enabled")
DEFAULT_BENCHMARK = Path("data/NAS-Bench-201-v1_1-096897.pth")


def validate_component_config(cfg, config_name=None):
    """Reject mislabeled or incomplete component runs before loading the benchmark."""
    components = ("moaco", "mopso", "randinject")
    supported = set(PHASE3_CONFIG_KEYS)
    unknown = [key for key in cfg if key.startswith(tuple(c + "_" for c in components))
               and key not in supported]
    if unknown:
        raise ValueError(f"unsupported component configuration fields: {sorted(unknown)}")
    enabled = []
    for component in components:
        flag = cfg.get(f"{component}_enabled", False)
        if not isinstance(flag, bool):
            raise ValueError(f"{component}_enabled must be a boolean")
        if flag:
            enabled.append(component)
    if len(enabled) > 1:
        raise ValueError("MOACO, MOPSO and RandInject must be separate configurations")
    labels = [config_name or "", Path(cfg.get("output_dir", "")).name]
    for component in components:
        if any(label.lower() == component or label.lower().endswith("_" + component)
               for label in labels) and component not in enabled:
            raise ValueError(f"{component} configuration requires {component}_enabled=True")
    if enabled:
        if cfg.get("variant", "main") != "main":
            raise ValueError("component experiments require the NSGA-II main variant")
        if cfg.get("cache_enabled") is not True:
            raise ValueError("component experiments require cache_enabled=True")
    if "mopso" in enabled:
        from src.operators.mopso import MOPSOParameters

        keys = ("mopso_inertia", "mopso_cognitive", "mopso_social", "mopso_velocity_limit")
        missing = [key for key in keys if cfg.get(key) is None]
        if missing:
            raise ValueError("MOPSO requires approved explicit values for: " + ", ".join(missing))
        MOPSOParameters(*(cfg[key] for key in keys))


def nsga2_run_config(cfg, seed, config_name=None):
    """Build the search configuration for both NSGA-II experiment entry points."""
    validate_component_config(cfg, config_name)
    run_cfg = {
        k: cfg.get(k, DEFAULTS_IF_MISSING[k]) if k in DEFAULTS_IF_MISSING else cfg[k]
        for k in CONFIG_KEYS
    }
    run_cfg.update({k: cfg[k] for k in PHASE3_CONFIG_KEYS if k in cfg})
    run_cfg["seed"] = seed
    return run_cfg


def expected_component(cfg):
    return next((name for name in ("moaco", "mopso", "randinject")
                 if cfg.get(f"{name}_enabled", False)), None)


def check_component_header(header, run_cfg):
    expected = expected_component(run_cfg)
    if expected and (header.get("component") != expected or header.get("config") != run_cfg):
        raise ValueError(f"{expected} run did not record the requested component/configuration")


class ComponentCheckedLogger:
    """Verify the search header before accepting a component run's records."""
    def __init__(self, logger, run_cfg):
        self.logger, self.run_cfg, self.first = logger, run_cfg, True

    def log(self, record):
        if self.first:
            check_component_header(record, self.run_cfg)
            self.first = False
        self.logger.log(record)

    __call__ = log


def check_existing_component_run(path, cfg, seed):
    if expected_component(cfg):
        with path.open(encoding="utf-8") as stream:
            header = json.loads(stream.readline())
        check_component_header(header, nsga2_run_config(cfg, seed))


def guard_component_outputs(path, cfg, overwrite):
    """Preserve completed, partial and orphaned component outputs."""
    if not expected_component(cfg):
        return
    if overwrite:
        raise ValueError("--overwrite is disabled for component experiments")
    path = Path(path)
    sidecar = path.with_name(f"{path.stem}.evals.jsonl")
    for partial in (path.with_name(path.name + ".part"),
                    sidecar.with_name(sidecar.name + ".part")):
        if partial.exists():
            raise FileExistsError(f"Preserving partial component output: {partial}")
    if sidecar.exists() and not path.exists():
        raise FileExistsError(f"Preserving orphaned component sidecar: {sidecar}")


def git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"cannot serialise {type(o).__name__}")


class JsonlLogger:
    """Writes one JSON record per line. The file only gets its final name when
    the run finishes, so a crashed run is never mistaken for a complete one.

    ASSUMPTION: run_nsga2 calls logger.log(record). Change the method name
    here if search.py uses a different one."""

    def __init__(self, path, *, exclusive=False):
        self.path = Path(path)
        self.tmp = self.path.with_name(self.path.name + ".part")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.tmp, "x" if exclusive else "w", encoding="utf-8")

    def log(self, record):
        self._f.write(json.dumps(record, default=_json_default) + "\n")
        self._f.flush()

    __call__ = log

    def close(self, complete):
        self._f.close()
        if complete:
            self.tmp.replace(self.path)



def benchmark_dataset(dataset):
    """Map experiment config dataset names to NAS-Bench-201 API keys."""
    mapping = {
        "cifar10": "cifar10-valid",
        "cifar10-valid": "cifar10-valid",
        "cifar100": "cifar100",
        "ImageNet16-120": "ImageNet16-120",
    }
    try:
        return mapping[dataset]
    except KeyError:
        raise ValueError(f"Unsupported benchmark dataset: {dataset}") from None


def make_latency_fn(api, dataset):
    """Return a cached NAS-Bench-201 latency lookup, in seconds."""
    latency_dataset = benchmark_dataset(dataset)
    cache = {}

    def latency_fn(arch):
        key = tuple(int(x) for x in arch)
        if key not in cache:
            benchmark_arch = arch_to_benchmark_string(key)
            index = api.query_index_by_arch(benchmark_arch)
            if index == -1:
                raise ValueError(
                    f"Architecture not found in NAS-Bench-201: {benchmark_arch}"
                )

            latency = float(api.get_latency(index, latency_dataset, hp="12"))
            if not np.isfinite(latency) or latency < 0:
                raise ValueError(f"Invalid benchmark latency: {latency}")

            cache[key] = latency

        return cache[key]

    return latency_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", help="override the config's seeds")
    ap.add_argument("--out", help="override the config's output_dir")
    ap.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    validate_component_config(cfg, Path(args.config).stem)
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    out_dir = Path(args.out or cfg["output_dir"])

    commit = git("rev-parse", "HEAD")
    tested = git("rev-parse", "tested^{commit}")  # None if no 'tested' tag yet
    if git("status", "--porcelain"):
        print("WARNING: uncommitted changes. Runs for the paper must use a clean, tagged commit.")
    print(f"commit={commit} tested_commit={tested} variant={cfg['variant']} seeds={len(seeds)}")

    # Load only when at least one seed needs a new search run. Existing logs
    # can supply a missing sidecar without initializing the benchmark.
    api = None

    for seed in seeds:
        path = out_dir / f"seed_{seed:02d}.jsonl"
        sidecar = path.with_name(f"{path.stem}.evals.jsonl")
        guard_component_outputs(path, cfg, args.overwrite)
        if path.exists() and not args.overwrite:
            check_existing_component_run(path, cfg, seed)
            if not sidecar.exists():
                try:
                    history = read_evaluation_history(path)
                    write_evaluation_sidecar(sidecar, history)
                except (OSError, TypeError, ValueError) as exc:
                    print(f"seed {seed:02d}: missing sidecar {sidecar}; "
                          f"cannot regenerate it: {exc}")
                else:
                    print(f"seed {seed:02d}: regenerated {sidecar} from run history")
            else:
                print(f"seed {seed:02d}: exists, skipping")
            continue
        if api is None:
            api = NASBench201API(str(args.benchmark), verbose=False)
        run_cfg = nsga2_run_config(cfg, seed, Path(args.config).stem)


        logger, ok, t0 = JsonlLogger(path, exclusive=bool(expected_component(cfg))), False, time.time()
        try:
            search_logger = ComponentCheckedLogger(logger, run_cfg) if expected_component(run_cfg) else logger
            # cache_enabled=False needs the evaluator from docs/interfaces.md Section 4
            dataset = benchmark_dataset(cfg.get("dataset", "cifar10"))
            ev_kwargs = {"dataset": dataset, "cache_enabled": run_cfg["cache_enabled"]}
            if run_cfg.get("cdp_enabled", False):
                evaluator = Evaluator(api=api, **ev_kwargs)
                latency_fn = make_latency_fn(api, dataset)
                out = run_nsga2(
                    run_cfg, evaluator, make_rngs(seed), search_logger,
                    latency_fn=latency_fn
                )
            else:
                out = run_nsga2(
                    run_cfg, Evaluator(api=api, **ev_kwargs),
                    make_rngs(seed), search_logger
                )
            write_evaluation_sidecar(
                sidecar, out["history"]
            )
            ok = True
        finally:
            logger.close(ok)
        print(f"seed {seed:02d}: unique={out['achieved_unique']} "
              f"stopped_by={out['stopped_by']} safeguard_hit={out.get('safeguard_hit', False)} "
              f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
