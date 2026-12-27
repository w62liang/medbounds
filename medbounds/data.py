"""
Observed-data distributions: estimating p_{yma.z} = P(Y=y, M=m, A=a | Z=z).
"""

from __future__ import annotations

from importlib import resources
from typing import Dict, Mapping, Optional, Sequence, Union

import numpy as np

from .model import CELLS, CELL_NAMES, cell_name

ArrayLike = Union[Sequence[int], np.ndarray]


class ObservedDistribution:
    """
    The 16 conditional probabilities p_{yma.z} = P(Y=y, M=m, A=a | Z=z).

    Internally stored as an array ``p[y, m, a, z]`` of shape (2, 2, 2, 2) with
    ``p[:, :, :, z].sum() == 1`` for each z.  Use :func:`estimate_probs` to
    build one from individual-level data, or :meth:`from_dict` /
    :meth:`from_array` to build one from known probabilities.
    """

    def __init__(self, p: np.ndarray, n: Optional[Mapping[int, int]] = None, tol: float = 1e-8):
        p = np.asarray(p, dtype=float)
        if p.shape != (2, 2, 2, 2):
            raise ValueError("p must have shape (2, 2, 2, 2), indexed p[y, m, a, z].")
        if np.any(p < -tol):
            raise ValueError("Probabilities must be non-negative.")
        for z in (0, 1):
            s = p[:, :, :, z].sum()
            if abs(s - 1) > 1e-6:
                raise ValueError(f"P(Y, M, A | Z={z}) sums to {s:.6f}, not 1.")
        self.p = np.clip(p, 0, None)
        self.n = dict(n) if n is not None else None

    # ---- constructors -----------------------------------------------------
    @classmethod
    def from_dict(cls, probs: Mapping[str, float]) -> "ObservedDistribution":
        """Build from a mapping such as ``{"p111.1": 0.2, "p110.1": 0.05, ...}``.

        Missing cells are taken to be 0.
        """
        p = np.zeros((2, 2, 2, 2))
        valid = set(CELL_NAMES)
        for key, val in probs.items():
            k = key if key.startswith("p") else "p" + key
            k = k.replace("_", "").replace("{", "").replace("}", "")
            if k not in valid:
                raise ValueError(f"Unknown cell {key!r}; expected names like 'p101.1'.")
            y, m, a, z = int(k[1]), int(k[2]), int(k[3]), int(k[5])
            p[y, m, a, z] = val
        return cls(p)

    @classmethod
    def from_array(cls, p: np.ndarray) -> "ObservedDistribution":
        """Build from an array indexed ``p[y, m, a, z]``."""
        return cls(np.asarray(p))

    @classmethod
    def from_vector(cls, b: Sequence[float]) -> "ObservedDistribution":
        """Build from a length-16 vector ordered as :data:`medbounds.model.CELLS`."""
        p = np.zeros((2, 2, 2, 2))
        for (y, m, a, z), v in zip(CELLS, b):
            p[y, m, a, z] = v
        return cls(p)

    # ---- accessors --------------------------------------------------------
    def __getitem__(self, key) -> float:
        if isinstance(key, str):
            k = key.lstrip("p")
            return float(self.p[int(k[0]), int(k[1]), int(k[2]), int(k[4])])
        return float(self.p[key])

    def as_vector(self) -> np.ndarray:
        """Length-16 vector ordered as :data:`medbounds.model.CELLS`."""
        return np.array([self.p[c] for c in CELLS])

    def as_dict(self) -> Dict[str, float]:
        return {cell_name(*c): float(self.p[c]) for c in CELLS}

    @property
    def compliance(self) -> float:
        """P(A=1 | Z=1) - P(A=1 | Z=0); the complier proportion under Assumption 4."""
        return float(self.p[:, :, 1, 1].sum() - self.p[:, :, 1, 0].sum())

    def itt(self, variable: str = "Y") -> float:
        """Intention-to-treat effect of Z on Y, M or A."""
        axis = {"Y": 0, "M": 1, "A": 2}[variable.upper()]
        idx1 = [slice(None)] * 4
        idx1[axis] = 1
        q = self.p[tuple(idx1)]  # shape (2, 2, 2) with z last
        return float(q[..., 1].sum() - q[..., 0].sum())

    def iv_inequality_violation(self, assumptions=None) -> float:
        """
        Largest violation of the testable implications of the model.

        Returns ``0.0`` when the distribution is compatible with Assumptions
        1-3 plus the given monotonicity assumptions, and a positive number
        (the minimal total-variation-type slack needed) otherwise.  See
        :func:`medbounds.bounds.compatibility_gap`.
        """
        from .bounds import compatibility_gap  # local import to avoid a cycle

        return compatibility_gap(self, assumptions)

    def __repr__(self) -> str:
        lines = ["ObservedDistribution  p_{yma.z} = P(Y=y, M=m, A=a | Z=z)"]
        for z in (1, 0):
            cells = [c for c in CELLS if c[3] == z]
            lines.append("  z=%d: " % z + "  ".join(f"{cell_name(*c)}={self.p[c]:.4f}" for c in cells))
        if self.n:
            lines.append(f"  sample sizes: n(z=1)={self.n.get(1)}, n(z=0)={self.n.get(0)}")
        return "\n".join(lines)


def _as_binary(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x)
    if hasattr(x, "to_numpy"):
        arr = x.to_numpy()
    if arr.dtype == bool:
        arr = arr.astype(int)
    uniq = set(np.unique(arr).tolist())
    if not uniq <= {0, 1}:
        raise ValueError(f"{name} must be binary (0/1); found values {sorted(uniq)}.")
    return arr.astype(int)


def estimate_probs(y: ArrayLike, m: ArrayLike, a: ArrayLike, z: ArrayLike,
                   weights: Optional[ArrayLike] = None) -> ObservedDistribution:
    """
    Empirical estimate of p_{yma.z} from individual-level binary data.

    Parameters
    ----------
    y, m, a, z : array-like of 0/1
        Outcome, mediator, received treatment and randomised assignment.
    weights : array-like, optional
        Non-negative sampling weights.
    """
    y, m, a, z = (_as_binary(v, nm) for v, nm in zip((y, m, a, z), "YMAZ"))
    if not (len(y) == len(m) == len(a) == len(z)):
        raise ValueError("y, m, a, z must have the same length.")
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    p = np.zeros((2, 2, 2, 2))
    n = {}
    for zz in (0, 1):
        mask = z == zz
        n[zz] = int(mask.sum())
        tot = w[mask].sum()
        if tot <= 0:
            raise ValueError(f"No observations with Z={zz}.")
        np.add.at(p[:, :, :, zz], (y[mask], m[mask], a[mask]), w[mask] / tot)
    return ObservedDistribution(p, n=n)


def load_jobs(raw: bool = False):
    """
    The JOBS II data (n = 899) used in Section 6 of the paper.

    Originally from the R package ``mediation`` (Tingley et al., 2014).
    With ``raw=False`` (default) returns a DataFrame with binary columns

    * ``Z`` = ``treat``  (randomised to the job-search workshop)
    * ``A`` = ``comply`` (attended at least one session)
    * ``M`` = ``job_dich`` (high job-search self-efficacy)
    * ``Y`` = 1 if ``work1 == "psyemp"`` (employed at follow-up)
    """
    import pandas as pd

    with resources.files("medbounds.datasets").joinpath("jobs.csv").open("r") as fh:
        df = pd.read_csv(fh, index_col=0)
    if raw:
        return df
    return pd.DataFrame({
        "Y": (df["work1"] == "psyemp").astype(int),
        "M": df["job_dich"].astype(int),
        "A": df["comply"].astype(int),
        "Z": df["treat"].astype(int),
    })
