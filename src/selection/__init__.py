"""Selection functions for NSGA-II."""
from .environmental_selection import environmental_selection
from .parent_selection import tournament_select

__all__ = ["environmental_selection", "tournament_select"]
