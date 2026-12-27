# medbounds

Sharp nonparametric bounds on natural indirect and direct effects (NIE and NDE) in
randomised experiments with **imperfect compliance** and **unmeasured
mediator–outcome confounding**.

This is the companion code for

> Liang, W. and Wu, C. *Nonparametric Bounds in Causal Mediation Analysis in the
> Presence of Unmeasured Confounding and Imperfect Compliance.* Under review.

The package does three things:

1. **Numeric bounds.** Given data (or the 16 probabilities `p_{yma.z}`), it computes the
   sharp bounds by solving the paper's linear programme directly.
2. **Closed-form bounds.** It derives the symbolic bounds (max/min of linear
   combinations of `p_{yma.z}`) with the Balke–Pearl dual-vertex method in exact
   rational arithmetic, and exports them as text or LaTeX.
3. **Transparent model code.** The response types, assumptions and estimands are
   written as plain Python functions of potential outcomes (`model.py`). This is
   the place to read to see how the linear programmes are built.

## Installation

Python 3.9 or later is required. To install directly from GitHub (needs `git`):

```bash
# numeric bounds (numpy, scipy, pandas, sympy)
pip install "git+https://github.com/w62liang/medbounds.git"

# numeric and closed-form bounds (adds pycddlib >= 3)
pip install "medbounds[symbolic] @ git+https://github.com/w62liang/medbounds.git"
```

To also get the examples, the exported formulas and the tests, download a copy and
install from it:

```bash
git clone https://github.com/w62liang/medbounds.git
cd medbounds
pip install -e ".[test]"        # everything above, plus pytest
```

The closed-form bounds are already written out in
[`formulas/bounds.md`](formulas/bounds.md), so they can be read without installing
anything.

## Quick start

```python
import medbounds as mb

df = mb.load_jobs()                              # JOBS II data used in the paper
p = mb.estimate_probs(df.Y, df.M, df.A, df.Z)    # p_{yma.z} = P(Y=y, M=m, A=a | Z=z)

mb.bounds(p, "NIE1")                    # Assumptions 1-3 only
# NIE1 in [-0.7950, 0.5850]  (Assumptions 1,2,3)

mb.bounds(p, "NIE1", assumptions=[4, 6])
# NIE1 in [-0.3733, 0.2917]  (Assumptions 1,2,3,4,6)

mb.bounds(p, "LNDE1", assumptions=[4, 5, 7])    # complier (local) parameter
# LNDE1 in [0.0156, 0.1791]  (Assumptions 1,2,3,4,5,7)

tab = mb.bounds_table(p)                # every estimand x every assumption set in the paper
print(mb.format_table(tab))

# one call from raw data
mb.mediation_bounds(df.Y, df.M, df.A, df.Z, estimands=["NIE1", "NDE0"],
                    assumption_sets=[(), (4,), (4, 5, 6, 7)])
```

The closed-form bounds:

```python
sb = mb.symbolic_bounds("NIE1", assumptions=[4, 6])
print(sb)
# Sharp bounds for NIE1 under Assumptions 1,2,3,4,6
#   lower = max of the following 2 terms:
#     -p001.0 - p010.0 - p110.0
#     -p001.1 - p010.1 - p110.1
#   upper = min of the following 2 terms:
#     p000.0 + p100.0 + p111.0
#     p000.1 + p100.1 + p111.1
sb.evaluate(p)       # (-0.3733, 0.2917), the same as the LP
print(sb.to_latex())
```

`python examples/export_formulas.py formulas/` writes the bounds for every estimand
under every assumption set in the paper, and the population bounds under
Assumptions 1–3 and 5, to `formulas/bounds.md` and `formulas/bounds.tex`.

## Notation

| Code | Paper | Meaning |
|---|---|---|
| `"NIE1"`, `"NIE0"` | δ̄(1), δ̄(0) | E[Y(a, M(1)) − Y(a, M(0))] |
| `"NDE1"`, `"NDE0"` | ξ̄(1), ξ̄(0) | E[Y(1, M(a)) − Y(0, M(a))] |
| `"TE"` | τ | E[Y(1, M(1)) − Y(0, M(0))] |
| `"LNIE1"`, …, `"LTE"` | δ̄ˡ(a), ξ̄ˡ(a), τˡ | the same, among compliers A(1) > A(0) |
| `p["p101.1"]` | p₁₀₁.₁ | P(Y=1, M=0, A=1 \| Z=1) |

Assumptions 1–3 (exclusion restriction, relevance, randomisation) are always imposed.
The monotonicity assumptions are selected by their numbers in the paper:

| `assumptions=` | Paper | Statement |
|---|---|---|
| `4` or `"A"` | Assumption 4 | A(1) ≥ A(0) (no defiers) |
| `5` or `"M"` | Assumption 5 | M(1) ≥ M(0) |
| `6` or `"Y-m"` | Assumption 6 | Y(a,1) ≥ Y(a,0), a = 0, 1 |
| `7` or `"Y-a"` | Assumption 7 | Y(1,m) ≥ Y(0,m), m = 0, 1 |

Local (complier) parameters require Assumption 4.

## How the bounds are computed

`model.py` follows Appendix A of the paper:

* Each unit has a response type `(O_y, O_m, O_a)`, with
  `O_y = (Y(1,1), Y(1,0), Y(0,1), Y(0,0))` (16 values), `O_m = (M(1), M(0))` and
  `O_a = (A(1), A(0))` (4 values each). The encoding is the same as in Tables 7–8
  of the appendix. `q` is the 256-vector of type probabilities.
* `constraint_matrix()` gives the 16 + 1 equalities `A q = b`. Row `(y,m,a,z)` is
  the indicator of the types with `A(z)=a, M(a)=m, Y(a,m)=y`. These rows are
  generated from that definition, not typed in by hand.
* A monotonicity assumption removes the response types that violate it
  (`allowed_types`).
* An estimand is a function of a response type (e.g. NIE(1):
  `t.Y(1, t.M(1)) - t.Y(1, t.M(0))`), which gives the objective vector `c`.
  `custom_estimand` lets you define new ones, e.g. a controlled direct effect.
* `bounds()` solves `min / max c'q  s.t.  A q = b, q ≥ 0` with HiGHS. For local
  parameters the optimum is divided by P(A=1|Z=1) − P(A=1|Z=0).
* `symbolic_bounds()` enumerates the vertices of the dual polyhedra
  `{w : A'w ≤ c}` and `{w : A'w ≥ c}` (pycddlib, exact arithmetic). Each vertex `w`
  gives one term `b'w` of the bound.

If an estimated distribution violates the model's testable implications (for
example, sampling noise breaks an instrumental inequality), the LP is infeasible.
In that case `bounds()` returns `NaN` with `status="infeasible"` and issues an
`IncompatibleDataWarning`. `compatibility_gap(p, assumptions)` measures the size of
the violation.

## Validation

`pytest tests/` checks the following:

* the encoding and the coefficient vectors agree with the formulas written out in
  Appendix A;
* for random type distributions that satisfy each assumption set, the true value of
  every estimand lies inside the computed bounds, and adding assumptions never
  widens them;
* the closed-form bounds equal the LP bounds for every estimand under the 8
  assumption sets of the paper and under Assumptions 1–3 and 5;
* the local total effect is point identified and equals the Wald estimator;
* the JOBS II bounds reproduce Tables 3–6 of the paper.

## Layout

```
medbounds/
  model.py      response types, assumptions, estimands, constraint matrix
  data.py       ObservedDistribution, estimate_probs, load_jobs
  bounds.py     numeric sharp bounds (LP), tables, compatibility check
  symbolic.py   closed-form bounds (dual vertex enumeration)
  datasets/jobs.csv
examples/
  jobs_analysis.py     reproduces Section 6 (JOBS II)
  export_formulas.py   writes all closed-form bounds to Markdown/LaTeX
tests/
```

## License

The code is released under the GNU General Public License v3 (see [`LICENSE`](LICENSE)).

`medbounds/datasets/jobs.csv` is the `jobs` dataset from the R package
[`mediation`](https://CRAN.R-project.org/package=mediation) (Tingley, Yamamoto, Hirose,
Keele and Imai, 2014, *Journal of Statistical Software* 59(5)). Please cite that package
if you use the data.
