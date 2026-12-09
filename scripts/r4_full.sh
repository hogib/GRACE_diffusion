#!/usr/bin/env bash
# Check below 600 km, firmed up (design doc B.13): the 32 -> 64 network with the standard extra
# inputs scored on every month of 2003-2010, then a network without extra inputs trained and
# scored the same way, to separate what GRACE's coarse field contributes from what the
# models' seasonal cycle, the land mask and the latitude contribute.
#
#   scripts/r4_full.sh
set -u
cd "$(dirname "$0")/.."
STEPS=${STEPS:-60000}; BATCH=${BATCH:-8}; WORKERS=${WORKERS:-22}; MEMBERS=${MEMBERS:-16}
MODELS=$(command ls data/proc/isimip_*.npz | xargs -n1 basename | sed 's/\.npz$//' | paste -sd, -)
mkdir -p runs/r4 runs/eval
LOG=runs/r4/full.log
score() {  # out-name extra-args
    echo "--- $(date -Is) score $1" | tee -a $LOG
    uv run python scripts/score_like_grace.py --first 2003-01 --last 2010-12 --stride 1 \
        --members $MEMBERS --truth grace_ddk5 --no-mask --out "runs/eval/like_grace_$1.csv" $2 2>&1 \
        | grep -v "Warning\|nanmean\|^20[01][0-9]-" | tee -a $LOG
}
echo "=== $(date -Is) full check at degrees 33-60" | tee -a $LOG
score std "--baselines --models --coast --ckpt network=runs/std-r4/best.pt"

name=plain-r4
if [ -f "runs/$name/log.csv" ] && [ "$(tail -n 1 "runs/$name/log.csv" | cut -d, -f1)" = "$STEPS" ]; then
    echo "--- $name already done" | tee -a $LOG
else
    echo "--- $(date -Is) train $name (32 -> 64, no extra inputs, batch $BATCH)" | tee -a $LOG
    uv run python -m grace_diffusion.train --dataset "$MODELS" --kind twin --rungs 64 \
        --p-mean -0.4 --p-std 1.6 --sigma-max 20 --steps $STEPS --batch $BATCH --workers $WORKERS \
        --out "runs/$name" > "runs/r4/$name.stdout" 2>&1
    echo "--- $(date -Is) $name exit $?: $(tail -n 1 "runs/$name/log.csv" 2>/dev/null)" | tee -a $LOG
fi
[ -f "runs/$name/best.pt" ] && score plain "--ckpt plain=runs/$name/best.pt"
echo "=== $(date -Is) r4 full done" | tee -a $LOG
