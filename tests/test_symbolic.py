import numpy as np
import pytest

pytest.importorskip("cdd")

import medbounds as mb
from test_medbounds import random_distribution



@pytest.mark.parametrize("assumptions", mb.PAPER_ASSUMPTION_SETS + [(5,)])
def test_symbolic_equals_lp(assumptions):
    names = mb.POPULATION_ESTIMANDS + (mb.LOCAL_ESTIMANDS if 4 in assumptions else [])
    dists = [random_distribution(assumptions)[0] for _ in range(15)]
    for name in names:
        sb = mb.symbolic_bounds(name, assumptions)
        for p in dists:
            lo, hi = sb.evaluate(p)
            r = mb.bounds(p, name, assumptions)
            assert lo == pytest.approx(r.lower, abs=1e-7)
            assert hi == pytest.approx(r.upper, abs=1e-7)


def test_symbolic_nie1_matches_paper_section3():
    import sympy as sp

    P = {n: sp.Symbol(n) for n in mb.CELL_NAMES}
    paper_lower = {
        -P["p000.1"] - P["p001.0"] - P["p010.0"] - P["p011.1"] - P["p100.1"] - P["p110.0"],
        -P["p000.0"] - P["p001.1"] - P["p010.1"] - P["p011.0"] - P["p100.0"] - P["p110.1"],
        P["p101.1"] + P["p111.1"] - 1,
    }
    paper_upper = {
        P["p000.0"] + P["p010.1"] + P["p100.0"] + P["p101.1"] + P["p110.1"] + P["p111.0"],
        P["p000.1"] + P["p010.0"] + P["p100.1"] + P["p101.0"] + P["p110.0"] + P["p111.1"],
        -P["p001.1"] - P["p011.1"] + 1,
    }
    sb = mb.symbolic_bounds("NIE1", [4])
    assert set(sb.lower_terms) == paper_lower
    assert set(sb.upper_terms) == paper_upper
    assert "\\max" in sb.to_latex()
