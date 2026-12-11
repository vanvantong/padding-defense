"""Cross-user attack (RQ1/RQ2): the observer predicts the target's page from the
padding received on its own connection.

Input: wide trace CSV (see data/README.md), one row per trial.
Output: one summary row per policy with
    20-way top-1 accuracy, pairwise accuracy (mean over page pairs),
    a Bayes-error lower bound from the 1-NN error (Cherubin, PoPETs 2017),
    a Fano lower bound on I(W;Y) in bits, and the observer-side Wasserstein distance.
Also writes accuracy as a function of the number of observed epochs.
"""
from __future__ import annotations

import argparse
import itertools
import math

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

WINDOWS_PER_EPOCH = 20


def features(X: np.ndarray, n_epochs: int) -> np.ndarray:
    """Summary features of the received-padding sequence, truncated to n_epochs."""
    X = X[:, : n_epochs * WINDOWS_PER_EPOCH]
    E = X.reshape(len(X), n_epochs, WINDOWS_PER_EPOCH)
    per_epoch = E.sum(axis=2)
    zero_windows = (E == 0).sum(axis=2)
    q = np.quantile(X, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1).T
    return np.hstack([per_epoch, zero_windows, q, X.mean(1, keepdims=True), X.std(1, keepdims=True)])


def fano_mi_lower_bound(err: float, k: int) -> float:
    """I(W;Y) >= log2 k - h(Pe) - Pe log2(k-1)."""
    if err <= 0:
        return math.log2(k)
    if err >= 1:
        return 0.0
    h = -err * math.log2(err) - (1 - err) * math.log2(1 - err)
    return max(0.0, math.log2(k) - h - err * math.log2(k - 1))


def ber_lower_bound_from_nn(r_nn: float, k: int) -> float:
    """Cover-Hart based lower bound on the Bayes error from the 1-NN error."""
    c = k / (k - 1)
    inside = max(0.0, 1 - c * r_nn)
    return (k - 1) / k * (1 - math.sqrt(inside))


def attack(df: pd.DataFrame, n_epochs: int, seed: int = 0):
    wcols = [c for c in df.columns if c.startswith("w")]
    tr, te = df[df.split == "train"], df[df.split == "test"]
    Xtr, Xte = features(tr[wcols].to_numpy(float), n_epochs), features(te[wcols].to_numpy(float), n_epochs)
    ytr, yte = tr.target_page.to_numpy(), te.target_page.to_numpy()
    rf = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    acc = float((rf.predict(Xte) == yte).mean())
    nn = KNeighborsClassifier(n_neighbors=1, metric="manhattan").fit(Xtr, ytr)
    r_nn = float((nn.predict(Xte) != yte).mean())
    return rf, acc, r_nn, (Xtr, ytr, Xte, yte)


def pairwise_accuracy(Xtr, ytr, Xte, yte, seed=0, max_pairs=None):
    pages = np.unique(ytr)
    pairs = list(itertools.combinations(pages, 2))
    if max_pairs:
        pairs = pairs[:max_pairs]
    accs = []
    for a, b in pairs:
        mtr, mte = np.isin(ytr, [a, b]), np.isin(yte, [a, b])
        clf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        clf.fit(Xtr[mtr], ytr[mtr])
        accs.append((clf.predict(Xte[mte]) == yte[mte]).mean())
    return float(np.mean(accs))


def observer_wasserstein(df: pd.DataFrame, first_epoch=2, last_epoch=8) -> float:
    """Mean over page pairs of W1 between per-epoch received-padding totals."""
    wcols = [c for c in df.columns if c.startswith("w")]
    X = df[wcols].to_numpy(float)
    E = X.reshape(len(X), -1, WINDOWS_PER_EPOCH).sum(2)[:, first_epoch - 1:last_epoch]
    samples = {p: E[(df.target_page == p).to_numpy()].ravel() for p in df.target_page.unique()}
    pages = sorted(samples)
    return float(np.mean([wasserstein_distance(samples[a], samples[b])
                          for a, b in itertools.combinations(pages, 2)]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces")
    ap.add_argument("--summary-out", required=True)
    ap.add_argument("--by-epoch-out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--max-pairs", type=int, default=None, help="limit pairs for a quick run")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.traces)
    source = ",".join(sorted(df.data_source.astype(str).unique()))
    rows, by_epoch = [], []
    for policy, d in df.groupby("policy", sort=False):
        k = d.target_page.nunique()
        _, acc, r_nn, (Xtr, ytr, Xte, yte) = attack(d, a.epochs)
        rows.append(dict(
            data_source=source, policy=policy, k=k,
            top1_acc_pct=round(100 * acc, 1),
            pairwise_acc_pct=round(100 * pairwise_accuracy(Xtr, ytr, Xte, yte, max_pairs=a.max_pairs), 1),
            ber_lower_bound=round(ber_lower_bound_from_nn(r_nn, k), 3),
            mi_lower_bound_bits=round(fano_mi_lower_bound(1 - acc, k), 3),
            wasserstein_bytes=round(observer_wasserstein(d[d.split == "test"]), 1),
        ))
        for T in range(1, a.epochs + 1):
            _, acc_T, _, _ = attack(d, T)
            by_epoch.append(dict(data_source=source, policy=policy, T_observed_epochs=T,
                                 accuracy_pct=round(100 * acc_T, 1)))
        print(rows[-1])
    pd.DataFrame(rows).to_csv(a.summary_out, index=False)
    pd.DataFrame(by_epoch).to_csv(a.by_epoch_out, index=False)
    print("wrote", a.summary_out, a.by_epoch_out)


if __name__ == "__main__":
    main()
