"""Plot cross-user 20-way attack accuracy vs. number of observed epochs,
with the DP identification bound for PPPA (Figure: attack vs. epochs).

Input: CSV with columns data_source, policy, T_observed_epochs, accuracy_pct
       [optional ci_low_pct, ci_high_pct]
"""
import argparse
import math

import matplotlib.pyplot as plt
import pandas as pd

from analysis.plotting import STYLES, setup, watermark_if_not_measured
from pppa.dp import identification_bound


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eps-per-epoch", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=20)
    a = ap.parse_args(argv)
    df = pd.read_csv(a.csv)
    setup()
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for key, (label, color, marker) in STYLES.items():
        d = df[df.policy == key].sort_values("T_observed_epochs")
        if d.empty:
            continue
        ax.plot(d.T_observed_epochs, d.accuracy_pct, marker=marker, ms=3, lw=1.2, color=color, label=label)
        if {"ci_low_pct", "ci_high_pct"} <= set(d.columns):
            ax.fill_between(d.T_observed_epochs, d.ci_low_pct, d.ci_high_pct, color=color, alpha=0.15, lw=0)
    T = list(range(1, int(df.T_observed_epochs.max()) + 1))
    ax.plot(T, [100 * identification_bound(a.eps_per_epoch * t, a.k) for t in T], "k--", lw=1,
            label=r"PPPA DP bound")
    ax.axhline(100 / a.k, color="gray", ls=":", lw=1, label="Chance")
    ax.set_xlabel("Epochs observed $T$")
    ax.set_ylabel(f"{a.k}-way attack accuracy (%)")
    ax.set_xticks(T)
    ax.set_ylim(0, None)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=6, ncol=2, loc="upper left", frameon=False)
    watermark_if_not_measured(fig, df.data_source)
    fig.tight_layout()
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
