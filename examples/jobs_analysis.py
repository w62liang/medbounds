"""
Reproduce the JOBS II analysis (Section 6, Tables 3-6) of Liang & Wu.

    python examples/jobs_analysis.py
"""
import pandas as pd

import medbounds as mb

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# 1. Data: Z = randomised to workshop, A = attended, M = high self-efficacy, Y = employed
df = mb.load_jobs()
p = mb.estimate_probs(df.Y, df.M, df.A, df.Z)
print(p, "\n")
print(f"Complier proportion P(A=1|Z=1) - P(A=1|Z=0) = {p.compliance:.3f}")
print(f"Local total effect (Wald)                     = {mb.bounds(p, 'LTE', [4]).lower:.3f}\n")

# 2. Data are compatible with every assumption set (instrumental inequalities hold)
for s in mb.PAPER_ASSUMPTION_SETS:
    print(f"compatibility gap, Assumptions {mb.model.describe_assumptions(s):15s}: "
          f"{mb.compatibility_gap(p, s):.2e}")

# 3. Bounds for all estimands under the paper's assumption sets
tab = mb.bounds_table(p)
print("\nPopulation parameters (Tables 3-4):")
print(mb.format_table(tab[tab.estimand.isin(mb.POPULATION_ESTIMANDS)]))
print("\nLocal (complier) parameters (Tables 5-6):")
print(mb.format_table(tab[tab.estimand.isin(mb.LOCAL_ESTIMANDS)]))

# 4. A single bound, and the closed-form expression behind it
print("\n", mb.bounds(p, "NIE1", assumptions=[4, 6]))
try:
    sb = mb.symbolic_bounds("NIE1", [4, 6])
    print(sb)
    print("evaluated:", sb.evaluate(p))
except ImportError:
    print("(install pycddlib>=3 to see the closed-form bounds)")
