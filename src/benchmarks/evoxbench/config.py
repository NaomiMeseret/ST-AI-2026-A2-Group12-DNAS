"""EvoXBench v1.0.5 C-10/MOP3 adapter contract and resource paths."""
from pathlib import Path

BENCHMARK_VERSION = "1.0.5"
TASK_NAME = "C-10/MOP3"
DATASET = "CIFAR-10"
SEARCH_SPACE = "NATS size via c10mop(3)"
N_GENES = 5
ARCH_CHOICES = (8, 16, 24, 32, 40, 48, 56, 64)
SPACE_SIZE = len(ARCH_CHOICES) ** N_GENES  # 32,768 NATS-size configurations

# Published raw column order: f^e, f_1^c (#Params), f_2^c (#FLOPs).
RAW_OBJECTIVE_NAMES = ("prediction_error", "parameters", "flops")
OBJECTIVE_INDICES = (0, 2)
OBJECTIVE_NAMES = ("validation_error", "flops")
OBJECTIVE_DIRECTIONS = ("min", "min")

OFFICIAL_INPUT_IS_CHANNEL_WIDTHS = False  # c10mop(3) accepts categorical indices in 0..7
TRUE_EVAL = False  # True selects the test split and is forbidden for search.
NORMALIZED_OBJECTIVES = False
VALIDATION_ERROR_UNIT = "percent"
PARAMETERS_UNIT = "millions"
OFFICIAL_FLOPS_UNIT = "millions"
PROJECT_FLOPS_UNIT = "MFLOPs"
FLOPS_DIVISOR = 1.0
NATS_REPETITIONS = 3

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "evoxbench" / "database"
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "evoxbench" / "data"
