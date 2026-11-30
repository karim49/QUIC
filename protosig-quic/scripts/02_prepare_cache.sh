#!/bin/bash
# Parse every CSV file once into a compact cache (cache_v2/). Takes a few hours.
source "$(dirname "$0")/common.sh"
$PY protosig.py --stage prepare --data-root "$CESNET_QUIC22_ROOT" --cache cache_v2
