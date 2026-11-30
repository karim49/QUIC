#!/bin/bash
# Development runs listed in Supplementary Table S1 (narrower encoder of width 128, other budgets and settings).
# The r3_* runs were scored on every fifth test file (--test-stride 5), all others on every flow.
source "$(dirname "$0")/common.sh"
B2="--balance-power 0.5 --epoch-flows 2000000 --provider-weight 0 --seed 1"
train abl_no_provider $B2
train final_s1        --balance-power 0.5 --epoch-flows 2000000 --provider-weight 0.3 --seed 1
for x in "r3_shift3to16|--shift-last 16" "r3_shift250|--shift-bytes 250" "r3_shift3to16_250|--shift-last 16 --shift-bytes 250" "r3_q07|--balance-power 0.7"; do
    n=${x%%|*}; o=${x#*|}
    [ -f "$n/report.md" ] || { say "training $n"; $PY protosig.py --stage train --test-stride 5 $B2 $o --out $n > $n.log 2>&1; }
done
train r4_tokens    $B2 --size-tokens on
train r4_twobranch $B2 --encoder two-branch
train r4_both      $B2 --encoder two-branch --size-tokens on
B3="--balance-power 0.5 --provider-weight 0 --encoder two-branch --size-tokens on --seed 1"
train r5_srvexact  $B3 --epoch-flows 2000000 --server-tokens full-exact
train r5_tok512d32 $B3 --epoch-flows 2000000 --tok-top 512 --tok-dim 32
train r5_epoch4m   $B3 --epoch-flows 4000000
train r6_epoch8m   $B3 --epoch-flows 8000000        # the candidate rejected in the last round
[ -f r6_adapt/report.md ] || $PY protosig.py --stage adapt --runs r5_epoch4m --test-stride 1 --out r6_adapt > r6_adapt.log 2>&1
