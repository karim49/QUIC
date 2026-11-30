#!/bin/bash
# ProtoSig, three seeds, and their ensemble (Table 1, 105 classes).
source "$(dirname "$0")/common.sh"
for s in 1 2 3; do train fin_s$s $FINAL --seed $s; done
$PY protosig.py --stage ensemble --runs fin_s1 fin_s2 fin_s3 --out fin_ens > fin_ens.log 2>&1
say "done: fin_s1-3/report.md, fin_ens/report.md"
