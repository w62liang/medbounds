"""
medbounds: sharp nonparametric bounds for natural direct and indirect effects
in randomised experiments with noncompliance and unmeasured confounding.

Companion code for Liang, W. and Wu, C. "Nonparametric Bounds in Causal
Mediation Analysis in the Presence of Unmeasured Confounding and Imperfect
Compliance", Journal of Causal Inference.

Quick start
-----------
>>> import medbounds as mb
>>> df = mb.load_jobs()
>>> p = mb.estimate_probs(df.Y, df.M, df.A, df.Z)
>>> mb.bounds(p, "NIE1", assumptions=[4, 6])        # numeric sharp bounds
>>> mb.bounds_table(p)                              # all estimands x assumption sets
>>> print(mb.symbolic_bounds("NIE1", [4]))          # closed-form bounds
"""

from .model import (
    A_TYPES,
    ALL_TYPES,
    ASSUMPTIONS,
    CELLS,
    CELL_NAMES,
    ESTIMANDS,
    LOCAL_ESTIMANDS,
    M_TYPES,
    POPULATION_ESTIMANDS,
    Y_TYPES,
    Estimand,
    ResponseType,
    allowed_types,
    constraint_matrix,
    custom_estimand,
    get_estimand,
    parse_assumptions,
)
from .data import ObservedDistribution, estimate_probs, load_jobs
from .bounds import (
    PAPER_ASSUMPTION_SETS,
    BoundResult,
    IncompatibleDataWarning,
    bounds,
    bounds_table,
    compatibility_gap,
    format_table,
    mediation_bounds,
)


def symbolic_bounds(*args, **kwargs):
    """Closed-form sharp bounds; see :func:`medbounds.symbolic.symbolic_bounds`."""
    from .symbolic import symbolic_bounds as _sb  # lazy: needs pycddlib

    return _sb(*args, **kwargs)


__version__ = "0.1.0"

__all__ = [
    "A_TYPES", "ALL_TYPES", "ASSUMPTIONS", "CELLS", "CELL_NAMES", "ESTIMANDS",
    "LOCAL_ESTIMANDS", "M_TYPES", "POPULATION_ESTIMANDS", "Y_TYPES", "Estimand",
    "ResponseType", "allowed_types", "constraint_matrix", "custom_estimand",
    "get_estimand", "parse_assumptions", "ObservedDistribution", "estimate_probs",
    "load_jobs", "PAPER_ASSUMPTION_SETS", "BoundResult", "IncompatibleDataWarning",
    "bounds", "bounds_table", "compatibility_gap", "format_table", "mediation_bounds",
    "symbolic_bounds", "__version__",
]
