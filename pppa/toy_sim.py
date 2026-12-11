"""TOY event-level simulator. NOT the testbed used in the paper.

It exists only so that the analysis scripts can be run end to end without
the real measurements. It replays synthetic per-window application-byte
profiles (one fixed random profile per "page") through the shaper and an
allocator, and records the padding received by the observer connection.
Numbers produced here are NOT the paper's results.

Output: a wide CSV with one row per trial:
    data_source, policy, epsilon, repetition, split, target_page, w000..wNNN
where wXXX is the padding (bytes) received by the observer in window XXX.
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

from .allocators import make_allocator
from .shaper import WindowShaper

WINDOWS_PER_EPOCH = 20     # 1 s epoch / 50 ms windows
N_EPOCHS = 8


def page_profile(page: int, n_windows: int) -> np.ndarray:
    """Synthetic application bytes per window for a page (deterministic per page)."""
    r = np.random.default_rng(10_000 + page)
    prof = np.zeros(n_windows, dtype=int)
    t = 0
    while t < n_windows:
        burst = int(r.integers(2, 12))
        gap = int(r.integers(0, 10))
        size = int(r.integers(200, 1900))
        prof[t:t + burst] = size + r.integers(-150, 150, size=len(prof[t:t + burst]))
        t += burst + gap
    return np.clip(prof, 0, None)


def run_trial(policy, target_page, observer_page, bg_pages, n_conns, seed, epsilon,
              jitter_rng) -> np.ndarray:
    n_windows = WINDOWS_PER_EPOCH * N_EPOCHS
    shaper = WindowShaper()
    kw = dict(budget_per_conn=8192, epsilon=epsilon, seed=seed)
    alloc = make_allocator(policy, **kw)
    conns = list(range(n_conns))            # 0 = target, 1 = observer, rest = background
    pages = [target_page, observer_page] + list(bg_pages)
    profiles = [page_profile(p, n_windows) for p in pages]
    received = np.zeros(n_windows, dtype=int)
    requested_total = sent_total = 0
    for e in range(N_EPOCHS):
        alloc.start_epoch(conns)
        for w in range(e * WINDOWS_PER_EPOCH, (e + 1) * WINDOWS_PER_EPOCH):
            order = jitter_rng.permutation(n_conns)        # arrival order within a window
            for c in order:
                app = int(profiles[c][w])
                req = shaper.padding_request(app)
                got = alloc.request(c, req)
                requested_total += req
                sent_total += got
                if c == 1:
                    received[w] = got
        alloc.end_epoch()
    return received, requested_total, sent_total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--satisfaction-out", required=True,
                    help="CSV: data_source, policy, epsilon, requested_bytes, sent_bytes (per trial)")
    ap.add_argument("--pages", type=int, default=20)
    ap.add_argument("--train", type=int, default=30, help="train trials per page and policy")
    ap.add_argument("--test", type=int, default=10, help="test trials per page and policy")
    ap.add_argument("--conns", type=int, default=8)
    ap.add_argument("--policies", default="fixed,immediate,deterministic,random,pppa")
    ap.add_argument("--epsilon", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    n_windows = WINDOWS_PER_EPOCH * N_EPOCHS
    with open(a.out, "w", newline="") as f, open(a.satisfaction_out, "w", newline="") as g:
        wr = csv.writer(f)
        ws = csv.writer(g)
        ws.writerow(["data_source", "policy", "epsilon", "requested_bytes", "sent_bytes"])
        wr.writerow(["data_source", "policy", "epsilon", "repetition", "split", "target_page"]
                    + [f"w{i:03d}" for i in range(n_windows)])
        for policy in a.policies.split(","):
            eps = a.epsilon if policy in ("pppa",) else ""
            for split, n in (("train", a.train), ("test", a.test)):
                for rep in range(n):
                    # observer workload and background schedule fixed within a repetition
                    rep_rng = np.random.default_rng([a.seed, rep, split == "test"])
                    observer_page = 100
                    bg = rep_rng.integers(101, 120, size=a.conns - 2)
                    for page in range(a.pages):
                        seed = int(rng.integers(1 << 31))
                        tr, req, sent = run_trial(policy, page, observer_page, bg, a.conns, seed,
                                       a.epsilon, np.random.default_rng(seed))
                        wr.writerow(["toy", policy, eps, rep, split, page] + tr.tolist())
                        ws.writerow(["toy", policy, eps, req, sent])
    print("wrote", a.out, a.satisfaction_out)


if __name__ == "__main__":
    main()
