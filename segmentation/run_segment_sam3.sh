#!/usr/bin/bash
#PBS -q default@pbs-m1.metacentrum.cz
#PBS -l walltime=4:0:0
#PBS -l select=1:ncpus=4:ngpus=1:mem=32gb:scratch_local=10gb:gpu_cap=sm_90
#PBS -N segment_sam3

set -euo pipefail

# separate env: SAM 3 needs a new transformers, MiewID needs transformers<5
source /storage/brno2/home/yauheni/miniconda3/bin/activate sam3

REPO="/storage/brno2/home/yauheni/MPV/animalclef2026"
DATA="/storage/brno2/home/yauheni/MPV"            # metadata.csv + images/
OUT="$DATA/segmented"
DATASETS="SalamanderID2025 TexasHornedLizards"
THRESHOLD=0.4

export HF_HOME="$DATA/hf_cache"                   # facebook/sam3 is gated, run `hf auth login` once

mkdir -p "$OUT"
python "$REPO/segmentation/segment_sam3.py" --data "$DATA" --out "$OUT" \
  --datasets $DATASETS --threshold "$THRESHOLD" > "$OUT/segment_sam3.log" 2>&1
