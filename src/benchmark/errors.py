"""Exceptions raised by benchmark evaluation."""


class InvalidArchitectureError(ValueError):
    """Raised when an architecture is not valid in the search space."""


class BenchmarkLookupError(LookupError):
    """Raised when a valid architecture is absent from the benchmark."""
