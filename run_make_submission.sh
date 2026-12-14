#!/usr/bin/bash
#PBS -q default@pbs-m1.metacentrum.cz
#PBS -l walltime=24:0:0
#PBS -l select=1:ncpus=4:ngpus=1:mem=32gb:scratch_local=10gb:gpu_mem=24gb
#PBS -N make_submission

set -euo pipefail
source /storage/brno2/home/yauheni/miniconda3/bin/activate monai

MPV="/storage/brno2/home/yauheni/MPV"
REPO="$MPV/animalclef2026"
OUT="$MPV/final_submission"

export HF_HOME="$MPV/hf_cache"
export TORCH_HOME="$MPV/torch_cache"   # SuperPoint / LightGlue weights

mkdir -p "$OUT"
python "$REPO/make_submission.py" \
  --data "$MPV" \
  --seg "$MPV/segmented" \
  --lizard-seg "$MPV/sam_compare_lizards/masks/horned" \
  --out "$OUT" \
  --lynx-ckpt "$MPV/weights/lynx_cone15_best.pt" \
  --turtle-ckpt "$MPV/weights/turtle_cone15_best.pt" \
  > "$OUT/make_submission.log" 2>&1

# leaky variant: --lynx-ckpt <czechlynx best.pt> --salamander-window 12
