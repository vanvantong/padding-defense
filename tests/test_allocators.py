"""Basic invariants: the hard cap holds for every policy and every random draw,
and the DP bound matches the values in the paper's Table 1."""
import numpy as np
import pytest

from pppa import identification_bound, make_allocator


@pytest.mark.parametrize("name", ["fixed", "immediate", "deterministic", "pppa", "random"])
def test_hard_cap(name):
    rng = np.random.default_rng(0)
    for seed in range(20):
        alloc = make_allocator(name, budget_per_conn=8192, seed=seed)
        conns = list(range(8))
        for _ in range(8):
            quotas = alloc.start_epoch(conns)
            if name not in ("immediate",):
                assert sum(q for q in quotas.values()) <= alloc.cap
            for _ in range(200):
                c = int(rng.integers(8))
                alloc.request(c, int(rng.integers(0, 2048)))
            assert alloc.sent_total <= alloc.cap
            assert all(alloc.sent[c] <= (quotas[c] if quotas[c] is not None else alloc.cap) for c in conns)
            alloc.end_epoch()


def test_fixed_isolation():
    alloc = make_allocator("fixed", budget_per_conn=1000)
    alloc.start_epoch([0, 1])
    alloc.request(0, 10_000)
    assert alloc.request(1, 1000) == 1000


def test_dp_bound_table():
    assert round(100 * identification_bound(0.5, 2), 1) == 62.2
    assert round(100 * identification_bound(0.5, 20), 1) == 8.0
    assert round(100 * identification_bound(4.0, 2), 1) == 98.2
    assert round(100 * identification_bound(4.0, 20), 1) == 74.2
