# shared settings for all scripts (sourced)
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}
export TF_CPP_MIN_LOG_LEVEL=3
export CESNET_QUIC22_ROOT=${CESNET_QUIC22_ROOT:-dataset}
say() { echo "[$(date '+%F %T')] $*"; }
train() {   # train <out> <options...>   (skips runs that already have a report)
    local out=$1; shift
    if [ -f "$out/report.md" ]; then say "$out exists, skipped"; return; fi
    say "training $out: $*"
    $PY protosig.py --stage train --test-stride 1 "$@" --out "$out" > "$out.log" 2>&1
}
# final configuration (Methodology): two-branch encoder of width 192, size tokens, soft balance q = 0.5,
# 4 M flows per epoch, two views with view dropout 0.3, shift augmentation +-150 B on packets 3-8, adaptive K
FINAL="--encoder two-branch --size-tokens on --width 192 --balance-power 0.5 --epoch-flows 4000000 --provider-weight 0"
