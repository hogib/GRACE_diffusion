#!/usr/bin/env bash
# CSR RL06.3 mascons in the check at degrees 33-60 (design doc B.13). A GRACE-only solution
# from another centre, regularised instead of filtered.
#
#   cpu   the mascon field as a candidate against DDK5 ITSG, and the candidates that need no
#         network (baselines, models' fields, coastline) against the mascon field as the truth
#   gpu   the networks against the mascon field as the truth
#
#   scripts/bench_csr.sh [cpu|gpu]
set -u
cd "$(dirname "$0")/.."
STAGE=${1:-cpu}; MEMBERS=${MEMBERS:-16}
mkdir -p runs/r4 runs/eval
LOG=runs/r4/bench_csr.log
score() {  # out-name args
    echo "--- $(date -Is) $1" | tee -a $LOG
    uv run python scripts/score_like_grace.py --first 2003-01 --last 2010-12 --stride 1 \
        --members $MEMBERS --no-mask --out "runs/eval/like_grace_$1.csv" $2 2>&1 \
        | grep -v "Warning\|nanmean\|^20[01][0-9]-" | tee -a $LOG
}
echo "=== $(date -Is) bench csr $STAGE" | tee -a $LOG
if [ "$STAGE" = cpu ]; then
    export CUDA_VISIBLE_DEVICES=
    score csr_vs_itsg "--truth grace_ddk5 --candidate csr-mascon=csr_mascon"
    score vs_csr_base "--truth csr_mascon --baselines --models --coast --candidate itsg-ddk5=grace_ddk5"
else
    CK=""
    for n in std-r4:network plain-r4:plain; do
        [ -f "runs/${n%%:*}/best.pt" ] && CK="$CK --ckpt ${n##*:}=runs/${n%%:*}/best.pt"
    done
    score vs_csr_net "--truth csr_mascon $CK"
fi
echo "=== $(date -Is) bench csr $STAGE done" | tee -a $LOG
