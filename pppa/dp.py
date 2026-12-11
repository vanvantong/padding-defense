"""Privacy accounting for the quota transcript (Section 4.3)."""
from __future__ import annotations

import math
from typing import Iterable


def composed_epsilon(per_epoch: Iterable[float]) -> float:
    """Basic (adaptive) composition over the epochs a workload can influence."""
    return float(sum(per_epoch))


def identification_bound(epsilon: float, k: int) -> float:
    """Upper bound on Pr[guess = W] for W uniform over k candidates when the
    observer's view is an epsilon-DP function of W (Eq. 6):
        e^eps / (e^eps + k - 1).
    For k = 2 this is the hypothesis-testing bound e^eps / (1 + e^eps)."""
    if k < 2:
        raise ValueError("k must be >= 2")
    e = math.exp(epsilon)
    return e / (e + k - 1)


if __name__ == "__main__":
    for eps in (0.25, 0.5, 1.0, 4.0):
        print(f"eps={eps:<5} k=2: {100*identification_bound(eps, 2):5.1f}%   "
              f"k=20: {100*identification_bound(eps, 20):5.1f}%")
