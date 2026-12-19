#!/usr/bin/env bash
# Detector experiments (proposal Sec. 6.1.2), sized to finish in about an hour on one 8 GB GPU.
# Usage: bash scripts/run_detector_experiments.sh  (from the project root)
set -e
export HF_HUB_OFFLINE=1
SYN_N=${SYN_N:-8000}          # synthetic training images (of 18,000)
COMMON="--batch-images 12 --workers 0 --val-limit 300"

T() { echo "=== $1  $(date +%T)"; }

T det_syn
python -m egm.train_detector --train synthetic_train --limit $SYN_N --epochs 1 \
  --val synthetic_val mhaldetect_dev $COMMON --out runs/det_syn

T det_claim_only
python -m egm.train_detector --train synthetic_train --limit $SYN_N --epochs 1 --no-image \
  --val synthetic_val mhaldetect_dev $COMMON --out runs/det_claim_only

T det_mhal
python -m egm.train_detector --train mhaldetect_train --epochs 2 \
  --val mhaldetect_dev $COMMON --out runs/det_mhal

T det_syn_mhal
python -m egm.train_detector --train mhaldetect_train --epochs 2 --init runs/det_syn/best.pt \
  --val mhaldetect_dev $COMMON --out runs/det_syn_mhal

for r in det_syn det_claim_only det_mhal det_syn_mhal; do
  T "eval $r"
  extra=""; [ "$r" = det_claim_only ] && extra="--no-image"
  python -m egm.train_detector --eval-only --init runs/$r/best.pt $extra \
    --val synthetic_test mhaldetect_test --batch-images 12 --workers 0 --val-limit 600 --out runs/$r
done

T "score POPE"
python -m egm.score_pope_detector --ckpt runs/det_syn_mhal/best.pt --tag syn_mhal
python -m egm.score_pope_detector --ckpt runs/det_syn/best.pt --tag syn
T done
