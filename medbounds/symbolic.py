"""
Closed-form (symbolic) sharp bounds via the Balke-Pearl dual vertex method.

For the lower bound of theta = c'q the primal problem is

    min c'q  s.t.  A q = b,  q >= 0                      (paper eq. A.1)

whose dual is  max b'w  s.t.  A'w <= c                   (paper eq. A.2).

The dual feasible set does not depend on the data, so enumerating its vertices
w_1, ..., w_K once gives the bound for *every* observed distribution:

    lower bound = max_k  b'w_k,

where b = (p_{111.1}, ..., p_{000.0}, 1).  The upper bound uses the vertices of
{w : A'w >= c}:  upper bound = min_k b'w_k.  Each b'w_k is a linear expression
in the p_{yma.z}; these are the entries listed in the paper.

Vertex enumeration uses exact rational arithmetic (pycddlib, GMP backend), so the
expressions are exact.  ``pycddlib >= 3`` is required for this module only.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import sympy as sp

from .data import ObservedDistribution
from .model import (
    AssumptionSpec,
    CELLS,
    CELL_NAMES,
    ESTIMANDS,
    Estimand,
    allowed_types,
    constraint_matrix,
    describe_assumptions,
    get_estimand,
    parse_assumptions,
)

#: sympy symbols for the 16 observable cells, ordered as ``CELLS``
P_SYMBOLS: List[sp.Symbol] = [sp.Symbol(n) for n in CELL_NAMES]
_SYM = dict(zip(CELLS, P_SYMBOLS))


def _cdd():
    try:
        import cdd.gmp as cddg  # pycddlib >= 3.0
        import cdd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Symbolic bounds need pycddlib >= 3.0 "
                          "(pip install 'pycddlib>=3')") from exc
    return cdd, cddg


def _dual_vertices(A: np.ndarray, c: np.ndarray, sense: int) -> List[Tuple[Fraction, ...]]:
    """
    Vertices of {w : sense * (c - A'w) >= 0}.

    sense = +1 gives the dual of the minimisation (lower bound),
    sense = -1 the dual of the maximisation (upper bound).
    """
    cdd, cddg = _cdd()
    rows = []
    for t in range(A.shape[1]):
        rows.append([Fraction(int(sense * c[t]))] + [Fraction(int(-sense * v)) for v in A[:, t]])
    mat = cddg.matrix_from_array(rows, rep_type=cdd.RepType.INEQUALITY)
    poly = cddg.polyhedron_from_matrix(mat)
    gen = cddg.copy_generators(poly)
    lin = set(gen.lin_set)
    verts = [tuple(r[1:]) for i, r in enumerate(gen.array) if r[0] != 0 and i not in lin]
    return verts


def _normalise(expr: sp.Expr) -> sp.Expr:
    """
    Shortest equivalent form of ``expr`` under sum_{y,m,a} p_{yma.z} = 1 (z = 0, 1).

    Within each z-block, sum_i c_i p_i can be rewritten as t + sum_i (c_i - t) p_i
    for any constant t.  We choose t to minimise the number of terms (ties: t = 0,
    then smallest |t|).  This reproduces the presentation used in the paper.
    """
    expr = sp.expand(expr)
    const = expr.as_coefficients_dict().get(sp.Integer(1), 0)
    out = sp.Integer(const)
    for z in (1, 0):
        syms = [_SYM[c] for c in CELLS if c[3] == z]
        coefs = [sp.Rational(expr.coeff(s)) for s in syms]
        candidates = {sp.Integer(0)} | set(coefs)

        def cost(t):
            return sum(1 for cc in coefs if cc - t != 0) + (1 if t != 0 else 0)

        best = min(candidates, key=lambda t: (cost(t), t != 0, abs(t)))
        out += best + sum((cc - best) * s for cc, s in zip(coefs, syms))
    return sp.expand(out)


class SymbolicBounds:
    """
    Sharp bounds as explicit formulas:  lower = max(lower_terms) / denom,
    upper = min(upper_terms) / denom,  with denom = 1 for population estimands
    and denom = P(A=1|Z=1) - P(A=1|Z=0) for complier (local) estimands.
    """

    def __init__(self, estimand: str, assumptions: Tuple[int, ...],
                 lower_terms: List[sp.Expr], upper_terms: List[sp.Expr],
                 denominator: sp.Expr = sp.Integer(1)):
        self.estimand = estimand
        self.assumptions = assumptions
        self.lower_terms = lower_terms
        self.upper_terms = upper_terms
        self.denominator = denominator
        self._f_lo = sp.lambdify(P_SYMBOLS, sp.Matrix(lower_terms) if lower_terms else sp.Matrix([0]), "numpy")
        self._f_hi = sp.lambdify(P_SYMBOLS, sp.Matrix(upper_terms) if upper_terms else sp.Matrix([0]), "numpy")
        self._f_den = sp.lambdify(P_SYMBOLS, denominator, "numpy")

    @property
    def is_local(self) -> bool:
        return self.denominator != 1

    def evaluate(self, p) -> Tuple[float, float]:
        """Plug an observed distribution into the formulas; returns (lower, upper)."""
        if not isinstance(p, ObservedDistribution):
            from .bounds import _as_distribution
            p = _as_distribution(p)
        v = p.as_vector()
        lo = float(np.max(np.asarray(self._f_lo(*v), dtype=float)))
        hi = float(np.min(np.asarray(self._f_hi(*v), dtype=float)))
        den = float(self._f_den(*v))
        return lo / den, hi / den

    # ---- presentation ------------------------------------------------------
    def __str__(self) -> str:
        a = describe_assumptions(self.assumptions)
        den = "" if not self.is_local else f"  /  ({self.denominator})"
        lo = "\n".join(f"    {e}" for e in self.lower_terms)
        hi = "\n".join(f"    {e}" for e in self.upper_terms)
        return (f"Sharp bounds for {self.estimand} under Assumptions {a}\n"
                f"  lower = max of the following {len(self.lower_terms)} terms{den}:\n{lo}\n"
                f"  upper = min of the following {len(self.upper_terms)} terms{den}:\n{hi}")

    __repr__ = __str__

    @staticmethod
    def _latex_term(e: sp.Expr) -> str:
        s = sp.latex(e)
        for n in CELL_NAMES:  # p111.1 -> p_{111.1}
            s = s.replace(n, f"p_{{{n[1:]}}}")
        return s

    def to_latex(self) -> str:
        """LaTeX code in the style of the paper's appendix."""
        name = {"NIE": r"\bar{\delta}", "NDE": r"\bar{\xi}", "TE": r"\tau"}
        e = self.estimand
        loc = e.startswith("L")
        core = e[1:] if loc else e
        base = next(v for k, v in name.items() if core.startswith(k))
        arg = core[len(next(k for k in name if core.startswith(k))):]
        sym = base + ("^l" if loc else "") + (f"({arg})" if arg else "")
        rows = lambda terms: " \\\\\n    ".join(self._latex_term(t) for t in terms)
        den = "" if not self.is_local else (r"\frac{1}{" + self._latex_term(self.denominator) + "}")
        return ("\\begin{align*}\n"
                f"{sym} &\\geq {den}\\max\\left\\{{\\begin{{array}}{{c}}\n    {rows(self.lower_terms)}\n"
                "\\end{array}\\right\\},\\\\\n"
                f"{sym} &\\leq {den}\\min\\left\\{{\\begin{{array}}{{c}}\n    {rows(self.upper_terms)}\n"
                "\\end{array}\\right\\}.\n\\end{align*}")


def _terms(A, c, mask, sense, b_sym) -> List[sp.Expr]:
    verts = _dual_vertices(A[:, mask], c[mask], sense)
    seen, out = set(), []
    for w in verts:
        e = sum(sp.Rational(wi.numerator, wi.denominator) * bi for wi, bi in zip(w, b_sym) if wi != 0)
        e = _normalise(sp.sympify(e))
        key = sp.srepr(e)
        if key not in seen:
            seen.add(key)
            out.append(e)
    out.sort(key=lambda e: (len(e.args), str(e)))
    return out


@lru_cache(maxsize=None)
def _symbolic_cached(name: str, nums: Tuple[int, ...]) -> SymbolicBounds:
    return _symbolic(get_estimand(name), nums)


def _symbolic(est: Estimand, nums: Tuple[int, ...]) -> SymbolicBounds:
    if est.local and 4 not in nums:
        raise ValueError(f"{est.name} requires Assumption 4.")
    A = constraint_matrix()               # 17 x 256, last row = sum(q) = 1
    b_sym = P_SYMBOLS + [sp.Integer(1)]
    mask = allowed_types(nums)
    c = est.coefficients()
    lower = _terms(A, c, mask, +1, b_sym)
    upper = _terms(A, c, mask, -1, b_sym)
    den = sp.Integer(1)
    if est.local:
        den = sum(_SYM[(y, m, 1, 1)] - _SYM[(y, m, 1, 0)] for y in (0, 1) for m in (0, 1))
    return SymbolicBounds(est.name, nums, lower, upper, den)


def symbolic_bounds(estimand: Union[str, Estimand] = "NIE1",
                    assumptions: AssumptionSpec = None) -> SymbolicBounds:
    """
    Derive the closed-form sharp bounds of ``estimand`` under ``assumptions``.

    Returns a :class:`SymbolicBounds`; print it, call ``.to_latex()``, or plug in
    data with ``.evaluate(p)``.  Built-in estimands are cached.  Under
    Assumptions 1-3 only, enumeration takes a little longer (tens of seconds).
    """
    est = get_estimand(estimand)
    nums = parse_assumptions(assumptions)
    if isinstance(estimand, Estimand) and ESTIMANDS.get(estimand.name) is not estimand:
        return _symbolic(est, nums)  # custom estimand: do not cache by name
    return _symbolic_cached(est.name, nums)
