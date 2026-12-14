#!/usr/bin/bash
#PBS -q default@pbs-m1.metacentrum.cz
#PBS -l walltime=24:0:0
#PBS -l select=1:ncpus=8:ngpus=1:mem=40gb:scratch_local=20gb:gpu_cap=sm_90
#PBS -N lynx_train

set -euo pipefail
source /storage/brno2/home/yauheni/miniconda3/bin/activate monai

MPV="/storage/brno2/home/yauheni/MPV"
REPO="$MPV/animalclef2026"
RUN_NAME="lynx_miewid_cone15"
OUT="$MPV/lynx/checkpoints/$RUN_NAME"

export WANDB_API_KEY=""            # or run `wandb login` once
export WANDB_DIR="$OUT"
export HF_HOME="$MPV/hf_cache"

mkdir -p "$OUT"
cd "$REPO/training"
python lynx_train.py \
  --data "$MPV/images/LynxID2025/train" \
  --metadata "$MPV/metadata.csv" \
  --backgrounds "$MPV/lynx/backgrounds_lynx" \
  --val-ids 29 36 84 88 95 97 \
  --batch-size 32 --workers 6 --seed 24 \
  --out "$OUT" \
  --epochs 50 --freeze-epochs 2 --warmup-epochs 1 \
  --lr-backbone 1e-5 --lr-loss 1e-3 --weight-decay 1e-4 \
  --margin 28.6 --scale 30 --subcenter-angle 15 \
  --wandb-project MPV --wandb-name "$RUN_NAME" \
  > "$OUT/train.log" 2>&1
