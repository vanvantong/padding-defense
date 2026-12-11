"""Padding allocation policies (Section 4 of the paper).

All allocators share one interface, driven once per epoch:

    alloc.start_epoch(conn_ids)          -> dict conn_id -> quota (bytes) or None
    alloc.request(conn_id, nbytes)       -> bytes granted (0..nbytes)
    alloc.end_epoch()                    -> None (updates state for the next epoch)

Every policy enforces the relay-wide cap B_t = budget_per_conn * N per epoch,
for every outcome of the randomization (Eq. 5 in the paper).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Hashable, Iterable, List, Optional

import numpy as np

ConnId = Hashable


class Allocator:
    """Common bookkeeping: per-epoch demand, grants and the relay-wide cap."""

    def __init__(self, budget_per_conn: int):
        self.budget_per_conn = int(budget_per_conn)
        self.conns: List[ConnId] = []
        self.cap = 0
        self.sent_total = 0
        self.demand: Dict[ConnId, int] = {}
        self.sent: Dict[ConnId, int] = {}

    def start_epoch(self, conn_ids: Iterable[ConnId]) -> Dict[ConnId, Optional[int]]:
        self.conns = list(conn_ids)
        self.cap = self.budget_per_conn * len(self.conns)
        self.sent_total = 0
        self.demand = {c: 0 for c in self.conns}
        self.sent = {c: 0 for c in self.conns}
        return self._assign_quotas()

    def _assign_quotas(self) -> Dict[ConnId, Optional[int]]:
        raise NotImplementedError

    def request(self, conn: ConnId, nbytes: int) -> int:
        nbytes = max(0, int(nbytes))
        self.demand[conn] += nbytes  # requested bytes, counted once, including denied ones
        granted = min(nbytes, self._available(conn), self.cap - self.sent_total)
        granted = max(0, granted)
        self.sent[conn] += granted
        self.sent_total += granted
        return granted

    def _available(self, conn: ConnId) -> int:
        raise NotImplementedError

    def end_epoch(self) -> None:
        pass


class FixedQuota(Allocator):
    """Each connection gets budget_per_conn bytes per epoch; no sharing."""

    def _assign_quotas(self):
        self.quota = {c: self.budget_per_conn for c in self.conns}
        return dict(self.quota)

    def _available(self, conn):
        return self.quota[conn] - self.sent[conn]


class ImmediateSharing(Allocator):
    """One common pool per epoch, served in arrival order."""

    def _assign_quotas(self):
        return {c: None for c in self.conns}

    def _available(self, conn):
        return self.cap - self.sent_total


@dataclass
class PeriodicConfig:
    budget_per_conn: int = 8192          # bytes per connection per epoch (B_t / N)
    reserve_fraction: float = 0.5        # rho
    n_groups: int = 4
    clip: int = 8192                     # C, bytes
    alpha: float = 1024.0                # smoothing per group, bytes
    epsilon: Optional[float] = 0.5       # None -> deterministic periodic allocation
    seed: Optional[int] = None


class PeriodicAllocator(Allocator):
    """Periodic allocation with a per-connection baseline and a reserve split
    across groups in proportion to (noisy) clipped excess demand.

    epsilon=None gives *deterministic periodic allocation*; a float gives PPPA
    with Laplace noise of scale C/epsilon on each group total (Eq. 3).
    """

    def __init__(self, cfg: PeriodicConfig):
        super().__init__(cfg.budget_per_conn)
        if not 0.0 <= cfg.reserve_fraction <= 1.0:
            raise ValueError("reserve_fraction must be in [0, 1]")
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.prev_scores: Optional[np.ndarray] = None   # privatized group summaries
        self.transcript: List[Dict[ConnId, int]] = []   # quota vectors (what DP protects)

    # -- grouping is public and independent of the protected workload
    def group_of(self, idx: int) -> int:
        return idx % self.cfg.n_groups

    def baseline(self) -> int:
        return int(math.floor((1.0 - self.cfg.reserve_fraction) * self.budget_per_conn))

    def _assign_quotas(self):
        n = len(self.conns)
        b = self.baseline()
        reserve = self.cap - b * n
        assert reserve >= 0
        members: Dict[int, List[ConnId]] = {}
        for i, c in enumerate(self.conns):
            members.setdefault(self.group_of(i), []).append(c)
        groups = sorted(members)
        if self.prev_scores is None:
            scores = np.zeros(self.cfg.n_groups)        # data-independent first split
        else:
            scores = self.prev_scores
        weights = np.array([scores[g] + self.cfg.alpha for g in groups], dtype=float)
        shares = reserve * weights / weights.sum() if n else weights
        self.quota = {}
        for g, a_g in zip(groups, shares):
            per_conn = int(math.floor(a_g / len(members[g])))
            for c in members[g]:
                self.quota[c] = b + per_conn
        assert sum(self.quota.values()) <= self.cap   # hard cap, Eq. 5
        self.transcript.append(dict(self.quota))
        self._members = members
        return dict(self.quota)

    def _available(self, conn):
        return self.quota[conn] - self.sent[conn]

    def end_epoch(self):
        b = self.baseline()
        s = np.zeros(self.cfg.n_groups)
        for g, cs in self._members.items():
            for c in cs:
                s[g] += min(self.cfg.clip, max(0, self.demand[c] - b))   # Eq. 2
        if self.cfg.epsilon is not None:
            noise = self.rng.laplace(0.0, self.cfg.clip / self.cfg.epsilon, size=s.shape)
            s = np.maximum(0.0, s + noise)                                 # Eq. 3
        self.prev_scores = s


class RandomReserveSplit(PeriodicAllocator):
    """Ablation: split the reserve among groups in uniformly random
    proportions each epoch, independently of demand."""

    def end_epoch(self):
        self.prev_scores = self.rng.dirichlet(np.ones(self.cfg.n_groups)) * 1e6


def make_allocator(name: str, **kw) -> Allocator:
    """Factory used by the scripts. Names: fixed, immediate, deterministic, pppa, random."""
    budget = kw.get("budget_per_conn", 8192)
    if name == "fixed":
        return FixedQuota(budget)
    if name == "immediate":
        return ImmediateSharing(budget)
    cfg = PeriodicConfig(**kw)
    if name == "deterministic":
        cfg.epsilon = None
        return PeriodicAllocator(cfg)
    if name == "pppa":
        return PeriodicAllocator(cfg)
    if name == "random":
        return RandomReserveSplit(cfg)
    raise ValueError(f"unknown allocator {name!r}")
