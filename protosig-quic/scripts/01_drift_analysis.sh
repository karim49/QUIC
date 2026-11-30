#!/bin/bash
# Drift measurement on the raw CSV files (Fig. 1, Supplementary Table S2) and the class-information probes.
source "$(dirname "$0")/common.sh"
$PY drift/raw_stats.py   --data-root "$CESNET_QUIC22_ROOT" --frac 0.02 --out raw_stats
$PY drift/class_stats.py --data-root "$CESNET_QUIC22_ROOT" --frac 0.02 --out class_stats
say "reports: raw_stats/raw_report.md, class_stats/class_report.md"
