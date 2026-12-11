# Data

`data/measurements/` must contain the **real** measurements behind the paper's tables and figures.
Set `data_source` to `measured` on every row; the plotting scripts watermark anything else.
Never place simulated or hand-written numbers here.

Third-party webpage resources are not redistributed.

## observer_traces.csv (cross-user attack, RQ1–RQ2)

One row per trial.

| Column | Meaning |
|---|---|
| `data_source` | `measured` |
| `policy` | `fixed`, `immediate`, `deterministic`, `random`, `pppa` |
| `epsilon` | per-epoch ε for `pppa`, empty otherwise |
| `repetition` | repetition index |
| `split` | `train` or `test` (disjoint collection runs) |
| `target_page` | index of the target page (0..19) |
| `w000` … `w159` | padding bytes received by the observer in each 50 ms window over epochs 1–8 |

## satisfaction_raw.csv (demand satisfaction, RQ2)

| Column | Meaning |
|---|---|
| `data_source` | `measured` |
| `policy`, `epsilon` | as above |
| `requested_bytes` | padding bytes requested by all shapers in the trial before quota enforcement |
| `sent_bytes` | padding bytes actually sent |

## Other tables

Add one CSV per remaining table or figure (WF accuracy and cost, sensitivity to concurrency,
link capacity, epoch duration, demand imbalance, reserve fraction, allocator runtime, RQ4 defenses),
with a short description of the columns here.
