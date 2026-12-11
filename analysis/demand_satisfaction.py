"""Padding demand satisfaction per policy: total padding bytes sent divided by
total padding bytes requested before quota enforcement (Section 5.1).

Input CSV columns: data_source, policy, epsilon, requested_bytes, sent_bytes
"""
import argparse

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    df = pd.read_csv(a.csv)
    df = df[df.requested_bytes > 0]
    g = df.groupby("policy", sort=False).agg(
        data_source=("data_source", lambda s: ",".join(sorted(s.astype(str).unique()))),
        requested=("requested_bytes", "sum"), sent=("sent_bytes", "sum")).reset_index()
    g["satisfaction_pct"] = (100 * g.sent / g.requested).round(1)
    g.to_csv(a.out, index=False)
    print(g)


if __name__ == "__main__":
    main()
