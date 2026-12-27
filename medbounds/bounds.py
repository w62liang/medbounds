"""
Sharp bounds by linear programming.

For an estimand theta = c'q (population) or theta = c'q / P(complier) (local),
the sharp bounds given an observed distribution p are

    lower = min c'q   s.t.  A_eq q = p,  q >= 0,  q_t = 0 for excluded types
    upper = max c'q   s.t.  the same constraints,

(divided by P(complier) = P(A=1|Z=1) - P(A=1|Z=0) for local estimands, which
requires Assumption 4).  This is exactly the primal problem (eq. A.1 in the
paper's appendix); the closed-form bounds in the paper are its dual solution
(see :mod:`medbounds.symbolic`).  Solving the primal numerically is fast
(256 variables, 16 constraints) and is always sharp.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import linprog

from .data import ObservedDistribution, estimate_probs
from .model import (
    AssumptionSpec,
    Estimand,
    LOCAL_ESTIMANDS,
    POPULATION_ESTIMANDS,
    allowed_types,
    constraint_matrix,
    describe_assumptions,
    get_estimand,
    parse_assumptions,
)

_A_EQ_FULL = constraint_matrix()   # 17 x 256 (last row = sum-to-one)
_A_EQ = _A_EQ_FULL[:-1]            # the 16 cell rows already imply sum(q) = 1
_HIGHS_OPTIONS = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)

#: assumption sets reported in Tables 3-6 of the paper, in the same order
PAPER_ASSUMPTION_SETS: List[Tuple[int, ...]] = [
    (), (4,), (4, 5), (4, 6), (4, 7), (4, 5, 6), (4, 5, 7), (4, 5, 6, 7),
]


class IncompatibleDataWarning(UserWarning):
    """The observed distribution violates the testable implications of the model."""


@dataclass
class BoundResult:
    """Sharp lower and upper bound of one estimand under one set of assumptions."""

    estimand: str
    lower: float
    upper: float
    assumptions: Tuple[int, ...] = ()
    status: str = "ok"
    info: Dict[str, float] = field(default_factory=dict)

    @property
    def width(self) -> float:
        return self.upper - self.lower

    @property
    def interval(self) -> Tuple[float, float]:
        return (self.lower, self.upper)

    def __iter__(self):
        yield self.lower
        yield self.upper

    def __repr__(self) -> str:
        a = describe_assumptions(self.assumptions)
        s = f"{self.estimand} in [{self.lower:.4f}, {self.upper:.4f}]  (Assumptions {a})"
        if self.status != "ok":
            s += f"  [{self.status}]"
        return s


def _as_distribution(p) -> ObservedDistribution:
    if isinstance(p, ObservedDistribution):
        return p
    if isinstance(p, dict):
        return ObservedDistribution.from_dict(p)
    arr = np.asarray(p, dtype=float)
    if arr.shape == (16,):
        return ObservedDistribution.from_vector(arr)
    return ObservedDistribution.from_array(arr)


def compatibility_gap(p, assumptions: AssumptionSpec = None) -> float:
    """
    Distance between ``p`` and the set of distributions allowed by the model.

    Solves  min t  s.t.  |A_eq q - p| <= t (elementwise), q >= 0, sum(q) = 1,
    with q restricted to the allowed response types.  The result is 0 (up to
    solver tolerance) iff the bounds LP is feasible, i.e. iff ``p`` satisfies the
    instrumental inequalities implied by the assumptions.
    """
    dist = _as_distribution(p)
    b = dist.as_vector()
    mask = allowed_types(assumptions)
    A = _A_EQ[:, mask].astype(float)
    n_q, n_r = A.shape[1], A.shape[0]
    # variables: q (n_q), t (1)
    c = np.zeros(n_q + 1)
    c[-1] = 1.0
    A_ub = np.vstack([
        np.hstack([A, -np.ones((n_r, 1))]),    #  A q - t <= b
        np.hstack([-A, -np.ones((n_r, 1))]),   # -A q - t <= -b
    ])
    b_ub = np.concatenate([b, -b])
    A_eq = np.hstack([np.ones((1, n_q)), np.zeros((1, 1))])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * (n_q + 1), method="highs", options=_HIGHS_OPTIONS)
    return float(res.fun) if res.status == 0 else float("nan")


def _solve(c: np.ndarray, b: np.ndarray, mask: np.ndarray, sense: int):
    """Optimise sense * c'q over the feasible set; returns (value, status)."""
    A = _A_EQ[:, mask].astype(float)
    res = linprog(sense * c[mask].astype(float), A_eq=A, b_eq=b,
                  bounds=(0, None), method="highs", options=_HIGHS_OPTIONS)
    if res.status == 0:
        return sense * res.fun, "ok"
    if res.status == 2:
        return float("nan"), "infeasible"
    return float("nan"), f"solver status {res.status}: {res.message}"


def bounds(p, estimand: Union[str, Estimand] = "NIE1",
           assumptions: AssumptionSpec = None, *,
           tol: float = 1e-9) -> BoundResult:
    """
    Sharp bounds of a mediation estimand.

    Parameters
    ----------
    p : ObservedDistribution, dict, (2,2,2,2) array or length-16 vector
        The observed conditional probabilities p_{yma.z}.
    estimand : str or Estimand
        One of ``"NIE1", "NIE0", "NDE1", "NDE0", "TE"`` (population) or
        ``"LNIE1", "LNIE0", "LNDE1", "LNDE0", "LTE"`` (compliers), or a custom
        :class:`~medbounds.model.Estimand`.
    assumptions : int, str or iterable
        Monotonicity assumptions in addition to Assumptions 1-3, given by the
        paper's numbers (4 = A(1)>=A(0), 5 = M(1)>=M(0), 6 = Y(a,1)>=Y(a,0),
        7 = Y(1,m)>=Y(0,m)) or names (see :data:`medbounds.model.ASSUMPTIONS`).

    Returns
    -------
    BoundResult
        ``lower``/``upper`` are NaN with ``status="infeasible"`` when ``p`` is
        incompatible with the assumptions (e.g. sampling noise makes an
        instrumental inequality fail); a warning is issued in that case.
    """
    dist = _as_distribution(p)
    est = get_estimand(estimand)
    nums = parse_assumptions(assumptions)
    if est.local and 4 not in nums:
        raise ValueError(
            f"{est.name} is a complier (local) parameter; its bounds require "
            "Assumption 4 (A(1) >= A(0)) so that the complier proportion is identified. "
            "Add 4 to `assumptions`.")
    mask = allowed_types(nums)
    c = est.coefficients()
    b = dist.as_vector()

    lo, s1 = _solve(c, b, mask, +1)
    hi, s2 = _solve(c, b, mask, -1)
    status = "ok" if (s1 == s2 == "ok") else (s1 if s1 != "ok" else s2)
    info = {}
    if est.local:
        pc = dist.compliance
        info["compliance"] = pc
        if pc <= tol:
            raise ValueError("Estimated complier proportion P(A=1|Z=1) - P(A=1|Z=0) "
                             f"is {pc:.4g}; local bounds are undefined.")
        lo, hi = lo / pc, hi / pc
    if status == "infeasible":
        warnings.warn(
            f"The observed distribution is incompatible with Assumptions "
            f"{describe_assumptions(nums)} (an instrumental inequality is violated); "
            f"bounds for {est.name} are NaN. compatibility_gap() measures the violation.",
            IncompatibleDataWarning, stacklevel=2)
    else:
        lo, hi = float(np.round(lo, 12)), float(np.round(hi, 12))
    return BoundResult(est.name, lo, hi, nums, status, info)


def bounds_table(p, estimands: Optional[Sequence[str]] = None,
                 assumption_sets: Optional[Sequence[AssumptionSpec]] = None,
                 *, digits: Optional[int] = None):
    """
    Bounds for several estimands under several assumption sets.

    Returns a long-format ``pandas.DataFrame`` with columns ``estimand``,
    ``assumptions`` (e.g. ``"1,2,3,4,6"``), ``lower``, ``upper``, ``width``
    and ``status``.  Local estimands are skipped for assumption sets that do not
    contain Assumption 4.  Use :func:`format_table` for a paper-style table.
    """
    import pandas as pd

    dist = _as_distribution(p)
    estimands = list(estimands) if estimands is not None else POPULATION_ESTIMANDS + LOCAL_ESTIMANDS
    sets = [parse_assumptions(s) for s in (assumption_sets or PAPER_ASSUMPTION_SETS)]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IncompatibleDataWarning)
        for s in sets:
            for e in estimands:
                est = get_estimand(e)
                if est.local and 4 not in s:
                    continue
                r = bounds(dist, est, s)
                rows.append(dict(estimand=r.estimand, assumptions=describe_assumptions(s),
                                 lower=r.lower, upper=r.upper, width=r.width, status=r.status))
    df = pd.DataFrame(rows)
    if digits is not None:
        df[["lower", "upper", "width"]] = df[["lower", "upper", "width"]].round(digits)
    if (df["status"] != "ok").any():
        bad = sorted(df.loc[df.status != "ok", "assumptions"].unique())
        warnings.warn(f"Observed distribution incompatible with assumption set(s) {bad}; "
                      "those bounds are NaN.", IncompatibleDataWarning, stacklevel=2)
    return df


def format_table(df, digits: int = 3):
    """Pivot the output of :func:`bounds_table` into an estimand x assumptions table of intervals."""
    fmt = lambda r: ("NA" if np.isnan(r.lower) else f"[{r.lower:.{digits}f}, {r.upper:.{digits}f}]")
    out = df.assign(bound=df.apply(fmt, axis=1))
    order_e = list(dict.fromkeys(df["estimand"]))
    order_a = list(dict.fromkeys(df["assumptions"]))
    tab = out.pivot(index="estimand", columns="assumptions", values="bound")
    return tab.loc[order_e, order_a].fillna("")


def mediation_bounds(y, m, a, z, estimands: Optional[Sequence[str]] = None,
                     assumption_sets: Optional[Sequence[AssumptionSpec]] = None,
                     *, weights=None, digits: Optional[int] = None):
    """
    One-call interface: estimate p_{yma.z} from data and compute plug-in bounds.

    Equivalent to ``bounds_table(estimate_probs(y, m, a, z), ...)``.
    """
    return bounds_table(estimate_probs(y, m, a, z, weights=weights), estimands,
                        assumption_sets, digits=digits)
