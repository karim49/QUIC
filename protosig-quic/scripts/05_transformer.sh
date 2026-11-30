#!/bin/bash
# Cross-attention transformer of our earlier work, retrained in the same pipeline (Table 1, Supplementary Table S1).
source "$(dirname "$0")/common.sh"
run() { local out=$1; shift; [ -f "$out/report.md" ] && { say "$out exists"; return; }
        say "training $out: $*"; $PY transformer_baseline.py --out "$out" "$@" > "$out.log" 2>&1; }
run tr_s1      --seed 1                                   # as originally designed
run tr_nohs    --seed 1 --zero-first 8                    # packets 1-8 zeroed
run tr_rec     --seed 1 --recipe on                       # with the drift-aware scheme
run tr_rec_sig --seed 1 --recipe on --head signatures --clipnorm 1.0
