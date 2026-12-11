"""Plot cross-user attack accuracy vs. padding demand satisfaction per policy.

Inputs: attack summary CSV (from cross_user_attack.py) and satisfaction CSV
(from demand_satisfaction.py); both have columns data_source and policy.
"""
import argparse

import matplotlib.pyplot as plt
import pandas as pd

from analysis.plotting import STYLES, setup, watermark_if_not_measured


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("attack_summary")
    ap.add_argument("satisfaction")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    att = pd.read_csv(a.attack_summary)
    sat = pd.read_csv(a.satisfaction)
    df = att.merge(sat[["policy", "satisfaction_pct", "data_source"]], on="policy", suffixes=("", "_sat"))
    setup()
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for key, (label, color, marker) in STYLES.items():
        d = df[df.policy == key]
        if not d.empty:
            ax.plot(d.top1_acc_pct, d.satisfaction_pct, marker, ms=5, color=color, label=label)
    k = int(df.k.iloc[0])
    ax.axvline(100 / k, color="gray", ls=":", lw=1)
    ax.set_xlabel(f"{k}-way cross-user attack accuracy (%)")
    ax.set_ylabel("Padding demand satisfied (%)")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=6, loc="lower right", frameon=False)
    watermark_if_not_measured(fig, list(df.data_source) + list(df.data_source_sat))
    fig.tight_layout()
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
