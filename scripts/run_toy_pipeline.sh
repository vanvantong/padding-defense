#!/usr/bin/env bash
# Runs the full analysis pipeline on TOY data produced by the toy simulator.
# The outputs are watermarked "TOY DATA" and are NOT the paper's results.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p out/toy
python -m pppa.toy_sim --out out/toy/traces.csv --satisfaction-out out/toy/satisfaction_raw.csv "$@"
python -m analysis.demand_satisfaction out/toy/satisfaction_raw.csv --out out/toy/satisfaction.csv
python -m analysis.cross_user_attack out/toy/traces.csv \
    --summary-out out/toy/attack_summary.csv --by-epoch-out out/toy/attack_by_epoch.csv
python -m analysis.plot_attack_vs_epochs out/toy/attack_by_epoch.csv --out out/toy/attack_vs_epochs.pdf
python -m analysis.plot_privacy_utility out/toy/attack_summary.csv out/toy/satisfaction.csv \
    --out out/toy/privacy_utility.pdf
echo "Done. Outputs in out/toy/ (TOY DATA, not the paper's results)."
