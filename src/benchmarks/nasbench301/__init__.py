"""NAS-Bench-301 (DARTS space, v1.0, CIFAR-10, surrogate-based) integration."""
from .config import DEFAULT_FLOPS, FlopsConfig
from .decoding import Genotype, decode, encode
from .encoding import GENES_PER_NODE, N_GENES, N_OPS, OPS, SPACE_SIZE, as_arch
from .evaluator import InvalidArchitectureError, NB301Evaluator, SurrogateError
from .flops import count_flops, layer_table
from .operators import crossover, initial_population, mutate, random_architecture, repair
from .validity import is_valid, validity_errors

__all__ = [
    "DEFAULT_FLOPS", "FlopsConfig", "Genotype", "decode", "encode", "N_GENES", "N_OPS", "OPS",
    "SPACE_SIZE", "GENES_PER_NODE", "as_arch", "InvalidArchitectureError", "NB301Evaluator",
    "SurrogateError", "count_flops", "layer_table", "crossover", "initial_population", "mutate",
    "random_architecture", "repair", "is_valid", "validity_errors",
]
