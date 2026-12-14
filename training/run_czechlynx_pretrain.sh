#!/usr/bin/bash
#PBS -q default@pbs-m1.metacentrum.cz
#PBS -l walltime=24:0:0
#PBS -l select=1:ncpus=8:ngpus=1:mem=48gb:scratch_local=20gb:gpu_cap=sm_90
#PBS -N czechlynx_pretrain

set -euo pipefail
source /storage/brno2/home/yauheni/miniconda3/bin/activate monai

MPV="/storage/brno2/home/yauheni/MPV"
REPO="$MPV/animalclef2026"
RUN_NAME="czechlynx_miewid_arcface"
OUT="$MPV/lynx/checkpoints/$RUN_NAME"

export WANDB_API_KEY=""            # or run `wandb login` once
export WANDB_DIR="$OUT"
export HF_HOME="$MPV/hf_cache"

mkdir -p "$OUT"
cd "$REPO/training"
python czechlynx_pretrain.py \
  --data "$MPV/CzechLynx" \
  --cache "$MPV/czechlynx_crops512" \
  --val-ids 20 --val-max 30 \
  --batch-size 32 --workers 7 --seed 42 \
  --out "$OUT" \
  --epochs 10 --freeze-epochs 1 --warmup-epochs 1 \
  --lr-backbone 2e-5 --lr-loss 1e-3 --weight-decay 1e-4 \
  --margin 28.6 --scale 30 --val-every 500 \
  --wandb-project lynx-descriptor --wandb-name "$RUN_NAME" \
  > "$OUT/train.log" 2>&1
