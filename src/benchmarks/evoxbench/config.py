"""Published C-10/MOP3 metadata and package/data paths.

The objective names/order and task dimension/cardinality come from the published
EvoXBench task table. Package-level encoding and objective scales are runtime
verification items because EvoXBench v1.0.5 and its database are not installed here.
"""
from pathlib import Path

BENCHMARK_VERSION = "1.0.5"
TASK_NAME = "C-10/MOP3"
DATASET = "CIFAR-10"
SEARCH_SPACE = "NATS size [verify package class]"
N_GENES = 5
ARCH_CHOICES = (8, 16, 24, 32, 40, 48, 56, 64)
SPACE_SIZE = len(ARCH_CHOICES) ** N_GENES  # 32,768, [verify] C-10/MOP3 package cardinality

# Published raw column order: f^e, f_1^c (#Params), f_2^c (#FLOPs).
RAW_OBJECTIVE_NAMES = ("prediction_error", "parameters", "flops")
OBJECTIVE_INDICES = (0, 2)
OBJECTIVE_NAMES = ("validation_error", "flops")
OBJECTIVE_DIRECTIONS = ("min", "min")

# [verify] Confirm the package takes channel widths rather than categorical indices,
# confirms `true_eval=True` selects database-backed NATS values, and report its units.
OFFICIAL_INPUT_IS_CHANNEL_WIDTHS = True
TRUE_EVAL = True
VALIDATION_ERROR_UNIT = "[verify: fraction or percent]"
PARAMETERS_UNIT = "[verify: count or millions]"
OFFICIAL_FLOPS_UNIT = "[verify: raw FLOPs or MFLOPs]"
# Match NAS-Bench-201 get_compute_costs(dataset)["flops"]. Mahi must confirm
# the official EvoXBench scale and set FLOPS_DIVISOR before using real results.
PROJECT_FLOPS_UNIT = "NB201 get_compute_costs()['flops'] scale [verify]"
FLOPS_DIVISOR = 1.0  # [verify] set from the official runtime unit before experiments.
NATS_REPETITIONS = 3  # NATS-Bench records three runs; [verify] how EvoXBench exposes them.

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "evoxbench" / "database"
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "evoxbench" / "data"
