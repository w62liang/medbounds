"""
The causal model behind the bounds: response types, assumptions, estimands,
and the linear-programming (Balke-Pearl) formulation.

Setting (Liang & Wu, "Nonparametric bounds in causal mediation analysis in the
presence of unmeasured confounding and imperfect compliance")
------------------------------------------------------------------------------
All variables are binary:

    Z  randomised treatment assignment (the instrument)
    A  treatment actually received
    M  mediator
    Y  outcome

with temporal order Z -> A -> M -> Y.  Under exclusion restriction
(Assumption 1) every unit is fully described by its *response type*

    O_a = (A(1), A(0))                       4 possible values
    O_m = (M(1), M(0))                       4 possible values
    O_y = (Y(1,1), Y(1,0), Y(0,1), Y(0,0))   16 possible values

so the population is a probability vector q over 16 * 4 * 4 = 256 types,
q[i, j, k] = P(O_y = o_y[i], O_m = o_m[j], O_a = o_a[k]).
The encodings below follow Tables 7 and 8 of the paper's appendix: type 0 is
"all ones" and the last type is "all zeros".

Under randomisation (Assumption 3), each observable probability

    p_{yma.z} = P(Y = y, M = m, A = a | Z = z)

is the total mass of the types with A(z) = a, M(a) = m and Y(a, m) = y.  These
16 equalities, together with sum(q) = 1 and q >= 0, are everything the observed
data tell us about q.  Monotonicity assumptions remove response types (force
their q to be 0).  Every estimand in the paper is linear in q, so its sharp
bounds are the optimal values of two linear programmes.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Dict, Iterable, List, Sequence, Tuple, Union

import numpy as np

# --------------------------------------------------------------------------
# Response types (paper appendix, Tables 7 and 8)
# --------------------------------------------------------------------------

#: o_y[i] = (Y(1,1), Y(1,0), Y(0,1), Y(0,0)), i = 0..15
Y_TYPES: List[Tuple[int, int, int, int]] = list(product([1, 0], repeat=4))
#: o_m[j] = (M(1), M(0)), j = 0..3
M_TYPES: List[Tuple[int, int]] = list(product([1, 0], repeat=2))
#: o_a[k] = (A(1), A(0)), k = 0..3   (k = 1 are compliers, k = 2 defiers)
A_TYPES: List[Tuple[int, int]] = list(product([1, 0], repeat=2))

N_Y, N_M, N_A = len(Y_TYPES), len(M_TYPES), len(A_TYPES)
N_TYPES = N_Y * N_M * N_A  # 256


class ResponseType:
    """A single principal stratum (o_y, o_m, o_a) with potential-outcome accessors."""

    __slots__ = ("i", "j", "k", "oy", "om", "oa")

    def __init__(self, i: int, j: int, k: int):
        self.i, self.j, self.k = i, j, k
        self.oy, self.om, self.oa = Y_TYPES[i], M_TYPES[j], A_TYPES[k]

    def A(self, z: int) -> int:
        """Potential treatment A(z)."""
        return self.oa[1 - z]

    def M(self, a: int) -> int:
        """Potential mediator M(a)."""
        return self.om[1 - a]

    def Y(self, a: int, m: int) -> int:
        """Potential outcome Y(a, m)."""
        return self.oy[2 * (1 - a) + (1 - m)]

    @property
    def is_complier(self) -> bool:
        return self.oa == (1, 0)

    @property
    def index(self) -> int:
        """Position of this type in the flattened q vector (i * 16 + j * 4 + k)."""
        return type_index(self.i, self.j, self.k)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"ResponseType(i={self.i}, j={self.j}, k={self.k})"


def type_index(i: int, j: int, k: int) -> int:
    """Flattened index of q[i, j, k]."""
    return (i * N_M + j) * N_A + k


#: all 256 response types, ordered as the flattened q vector
ALL_TYPES: List[ResponseType] = [
    ResponseType(i, j, k) for i in range(N_Y) for j in range(N_M) for k in range(N_A)
]

# --------------------------------------------------------------------------
# Observable cells p_{yma.z}
# --------------------------------------------------------------------------

#: Order of the 16 observable cells used everywhere in the package
#: (z = 1 block first, then z = 0; within a block (y, m, a) = 111, 110, ..., 000).
CELLS: List[Tuple[int, int, int, int]] = [
    (y, m, a, z) for z in (1, 0) for y, m, a in product([1, 0], repeat=3)
]


def cell_name(y: int, m: int, a: int, z: int) -> str:
    """Name of an observable cell in the paper's notation, e.g. ``'p101.1'``."""
    return f"p{y}{m}{a}.{z}"


CELL_NAMES: List[str] = [cell_name(*c) for c in CELLS]


def constraint_matrix() -> np.ndarray:
    """
    The 17 x 256 matrix ``A_eq`` of the primal LP.

    Row r < 16 is the indicator of the response types that generate the
    observable cell ``CELLS[r]``; the last row is all ones (sum(q) = 1).
    """
    rows = []
    for (y, m, a, z) in CELLS:
        rows.append(
            [1 if (t.A(z) == a and t.M(a) == m and t.Y(a, m) == y) else 0 for t in ALL_TYPES]
        )
    rows.append([1] * N_TYPES)
    return np.array(rows, dtype=int)


# --------------------------------------------------------------------------
# Assumptions
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Assumption:
    number: int
    key: str
    description: str
    holds: Callable[[ResponseType], bool]


#: Monotonicity assumptions of the paper (Assumptions 1-3 are always imposed).
ASSUMPTIONS: Dict[int, Assumption] = {
    4: Assumption(4, "monotone_A", "Treatment-assignment monotonicity: A(1) >= A(0)",
                  lambda t: t.A(1) >= t.A(0)),
    5: Assumption(5, "monotone_M", "Mediator-treatment monotonicity: M(1) >= M(0)",
                  lambda t: t.M(1) >= t.M(0)),
    6: Assumption(6, "monotone_Y_m", "Outcome-mediator monotonicity: Y(a,1) >= Y(a,0), a = 0, 1",
                  lambda t: all(t.Y(a, 1) >= t.Y(a, 0) for a in (0, 1))),
    7: Assumption(7, "monotone_Y_a", "Outcome-treatment monotonicity: Y(1,m) >= Y(0,m), m = 0, 1",
                  lambda t: all(t.Y(1, m) >= t.Y(0, m) for m in (0, 1))),
}

_ASSUMPTION_ALIASES = {a.key.lower(): n for n, a in ASSUMPTIONS.items()}
_ASSUMPTION_ALIASES.update({"a": 4, "m": 5, "y-m": 6, "y_m": 6, "y-a": 7, "y_a": 7})

AssumptionSpec = Union[None, int, str, Iterable[Union[int, str]]]


def parse_assumptions(assumptions: AssumptionSpec) -> Tuple[int, ...]:
    """
    Normalise an assumption specification to a sorted tuple of paper numbers.

    Accepted forms: ``None`` / ``[]`` (Assumptions 1-3 only), an int (4-7), a
    key such as ``"monotone_A"``, a short alias (``"A"``, ``"M"``, ``"Y-m"``,
    ``"Y-a"``), or any iterable of these.  Numbers 1-3 are accepted and ignored
    because they are always imposed.
    """
    if assumptions is None:
        return ()
    if isinstance(assumptions, (int, str)):
        assumptions = [assumptions]
    out = set()
    for item in assumptions:
        if isinstance(item, (int, np.integer)):
            n = int(item)
        else:
            s = str(item).strip()
            n = int(s) if s.isdigit() else _ASSUMPTION_ALIASES.get(s.lower())
            if n is None:
                raise ValueError(f"Unknown assumption {item!r}. Use 4-7 or one of "
                                 f"{sorted(_ASSUMPTION_ALIASES)}.")
        if n in (1, 2, 3):
            continue
        if n not in ASSUMPTIONS:
            raise ValueError(f"Unknown assumption number {n}; valid numbers are 4-7.")
        out.add(n)
    return tuple(sorted(out))


def allowed_types(assumptions: AssumptionSpec = None) -> np.ndarray:
    """Boolean mask over the 256 response types that satisfy the assumptions."""
    nums = parse_assumptions(assumptions)
    return np.array([all(ASSUMPTIONS[n].holds(t) for n in nums) for t in ALL_TYPES])


def describe_assumptions(assumptions: AssumptionSpec = None) -> str:
    nums = (1, 2, 3) + parse_assumptions(assumptions)
    return ",".join(str(n) for n in nums)


# --------------------------------------------------------------------------
# Estimands
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Estimand:
    """A causal parameter E[f(type)] or E[f(type) | complier]."""

    name: str
    description: str
    contrast: Callable[[ResponseType], float]
    local: bool = False  # True: conditional on compliers A(1) > A(0)

    def coefficients(self) -> np.ndarray:
        """
        Objective vector c (length 256).

        For population estimands theta = c' q.  For local estimands c' q is the
        *joint* quantity E[f(type) * 1{complier}]; theta = c' q / P(complier).
        """
        c = []
        for t in ALL_TYPES:
            v = self.contrast(t)
            if self.local and not t.is_complier:
                v = 0
            c.append(v)
        return np.array(c, dtype=int)


def _nie(a):
    return lambda t: t.Y(a, t.M(1)) - t.Y(a, t.M(0))


def _nde(a):
    return lambda t: t.Y(1, t.M(a)) - t.Y(0, t.M(a))


def _te(t):
    return t.Y(1, t.M(1)) - t.Y(0, t.M(0))


ESTIMANDS: Dict[str, Estimand] = {
    "NIE1": Estimand("NIE1", "delta(1) = E[Y(1,M(1)) - Y(1,M(0))]", _nie(1)),
    "NIE0": Estimand("NIE0", "delta(0) = E[Y(0,M(1)) - Y(0,M(0))]", _nie(0)),
    "NDE1": Estimand("NDE1", "xi(1) = E[Y(1,M(1)) - Y(0,M(1))]", _nde(1)),
    "NDE0": Estimand("NDE0", "xi(0) = E[Y(1,M(0)) - Y(0,M(0))]", _nde(0)),
    "TE": Estimand("TE", "tau = E[Y(1,M(1)) - Y(0,M(0))]", _te),
    "LNIE1": Estimand("LNIE1", "delta^l(1) = E[Y(1,M(1)) - Y(1,M(0)) | complier]", _nie(1), True),
    "LNIE0": Estimand("LNIE0", "delta^l(0) = E[Y(0,M(1)) - Y(0,M(0)) | complier]", _nie(0), True),
    "LNDE1": Estimand("LNDE1", "xi^l(1) = E[Y(1,M(1)) - Y(0,M(1)) | complier]", _nde(1), True),
    "LNDE0": Estimand("LNDE0", "xi^l(0) = E[Y(1,M(0)) - Y(0,M(0)) | complier]", _nde(0), True),
    "LTE": Estimand("LTE", "tau^l = E[Y(1,M(1)) - Y(0,M(0)) | complier]", _te, True),
}

POPULATION_ESTIMANDS = ["NIE1", "NIE0", "NDE1", "NDE0"]
LOCAL_ESTIMANDS = ["LNIE1", "LNIE0", "LNDE1", "LNDE0"]

_ESTIMAND_ALIASES = {
    "delta1": "NIE1", "delta0": "NIE0", "xi1": "NDE1", "xi0": "NDE0",
    "ate": "TE", "tau": "TE", "late": "LTE", "tau_l": "LTE",
}


def get_estimand(estimand: Union[str, Estimand]) -> Estimand:
    """Look up an estimand by name ("NIE1", "LNDE0", ...) or pass one through."""
    if isinstance(estimand, Estimand):
        return estimand
    key = str(estimand).upper().replace("(", "").replace(")", "").replace("_", "")
    if key in ESTIMANDS:
        return ESTIMANDS[key]
    alias = _ESTIMAND_ALIASES.get(str(estimand).lower())
    if alias:
        return ESTIMANDS[alias]
    raise ValueError(f"Unknown estimand {estimand!r}; choose from {list(ESTIMANDS)}.")


def custom_estimand(name: str, contrast: Callable[[ResponseType], float],
                    local: bool = False, description: str = "") -> Estimand:
    """
    Define a new estimand E[f(type)] (or E[f(type) | complier] if ``local``).

    Example: the controlled direct effect at m = 1,
    ``custom_estimand("CDE1", lambda t: t.Y(1, 1) - t.Y(0, 1))``.
    """
    return Estimand(name, description or name, contrast, local)
