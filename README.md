# PPPA: Private Periodic Padding Allocation — artifact

Artifact for the paper *"When Padding Budgets Are Shared: Cross-User Privacy in Dual-Hop Relays"* (under submission).


## Contents

| Path | What it is | Paper section |
|---|---|---|
| `pppa/allocators.py` | Fixed quotas, immediate sharing, deterministic periodic allocation, PPPA (Laplace-noised periodic allocation), and the random-reserve-split ablation, all behind one interface and all enforcing the hard padding cap | §4.1–4.3, §5.1 |
| `pppa/dp.py` | Basic composition and the identification bound `e^ε / (e^ε + k − 1)` | §4.3, Table 1 |
| `pppa/shaper.py` | The 50 ms window shaper used in the primary configuration | §5.1 |
| `analysis/cross_user_attack.py` | Cross-user attack (20-way and pairwise accuracy), 1-NN Bayes-error lower bound, Fano mutual-information lower bound, observer-side Wasserstein distance, accuracy vs. observed epochs | §5.1, RQ1–RQ2 |
| `analysis/demand_satisfaction.py` | Padding demand satisfaction per policy | §5.1, RQ2 |
| `analysis/plot_*.py` | Figures from CSV inputs | Figures in §5 |
| `pppa/toy_sim.py` | **Toy** simulator that generates synthetic traces so the pipeline can run without the testbed. It is *not* the testbed and does *not* reproduce the paper's numbers | — |
| `tests/` | Invariants: hard cap for every policy and random draw, fixed-quota isolation, Table 1 values | §4.3 |
| `data/` | Measurement data (see `data/README.md`) | — |

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest -q                          # invariants (about 1 s)
python -m pppa.dp                  # prints the bounds in Table 1
bash scripts/run_toy_pipeline.sh   # toy end-to-end run, about 5-10 min on a laptop
```

`run_toy_pipeline.sh` writes CSVs and PDFs to `out/toy/`. Every figure built from data whose
`data_source` column is not `measured` carries a **TOY DATA** / **NOT MEASURED** watermark.

## Reproducing the paper's analyses from the measurements

```bash
python -m analysis.cross_user_attack data/measurements/observer_traces.csv \
    --summary-out out/attack_summary.csv --by-epoch-out out/attack_by_epoch.csv
python -m analysis.demand_satisfaction data/measurements/satisfaction_raw.csv --out out/satisfaction.csv
python -m analysis.plot_attack_vs_epochs out/attack_by_epoch.csv --out out/attack_vs_epochs.pdf
python -m analysis.plot_privacy_utility out/attack_summary.csv out/satisfaction.csv --out out/privacy_utility.pdf
```

Input formats are specified in `data/README.md`.

## Using the allocator

```python
from pppa import make_allocator
alloc = make_allocator("pppa", budget_per_conn=8192, reserve_fraction=0.5,
                       n_groups=4, clip=8192, alpha=1024, epsilon=0.5, seed=1)
for epoch in range(8):
    quotas = alloc.start_epoch(conn_ids)       # fixed for the epoch
    granted = alloc.request(conn_id, nbytes)   # call for every shaper request
    alloc.end_epoch()                          # privatized update for the next epoch
```

Parameters match §5.1: 1 s epochs, cap `B_t = 8192·N` bytes, 4 KiB baseline (ρ = 0.5),
4 groups by connection index, `C = 8 KiB`, `α = 1 KiB`, `ε_t = 0.5`.

## License

Released for review. License to be added upon publication.
