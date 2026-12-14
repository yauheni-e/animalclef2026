# AnimalCLEF 2026 – semester project (MPV)

Individual re-identification of lynx, sea turtles, salamanders and horned lizards.
The test photos of every dataset have to be clustered into individuals (metric: ARI).

| dataset | method | ARI on test |
|---|---|---|
| LynxID2025 | MiewID fine-tuned with cone ArcFace, query expansion, agglomerative clustering | 0.49 |
| SeaTurtleID2022 | MegaDescriptor fine-tuned with cone ArcFace, same-day bonus, agglomerative clustering | 0.71 |
| SalamanderID2025 | SAM 3 mask, alignment, SuperPoint + LightGlue, two-stage clustering | 0.84 |
| TexasHornedLizards | SAM 3 mask, alignment, SuperPoint + LightGlue, agglomerative clustering | 0.97 |

With the two allowed leaks (lynx model trained on CzechLynx, salamander image_id order) lynx gets 0.79
and salamanders 0.90.

## Layout

```
segmentation/segment_sam3.py      SAM 3 masks (text prompt = species)
training/cone_arcface.py          ArcFace with orientation sub-centers inside a cone around the class center
training/lynx_train.py            lynx: MiewID-msv3 fine-tuning (+ lynx_model.py)
training/czechlynx_pretrain.py    lynx: MiewID trained on CzechLynx (leaky variant)
training/turtle_train.py          turtles: MegaDescriptor fine-tuning (+ turtle_model.py, turtle_augment.py)
make_submission.py                final submission for all four datasets
run_*.sh                          PBS scripts we used on MetaCentrum
samples/                          a few salamander and lizard test photos with masks
```

## Data

All scripts take `--data`, the competition folder as downloaded from Kaggle; `metadata.csv` is read
from it, paths in the csv are relative to it. Masks from `segment_sam3.py` go to a separate folder (`--seg`)
with the same relative paths:

```
<data>/
  metadata.csv                 image_id, identity, path, date, orientation, species, split, dataset
  images/
    LynxID2025/train/...       lynx_train.py: --data <data>/images/LynxID2025/train --metadata <data>/metadata.csv
    LynxID2025/test/...
    SeaTurtleID2022/...
    SalamanderID2025/...
    TexasHornedLizards/...
<data>/segmented/              output of segment_sam3.py, used as --seg
  masks/SalamanderID2025/test/<name>.png
  masks/TexasHornedLizards/test/<name>.png
```

`samples/` has exactly this layout (`samples/metadata.csv`, `samples/images/`, `samples/segmented/masks/`),
only with a few photos. Only the test rows of `metadata.csv` are clustered.

## Setup

Two environments, because SAM 3 and MiewID need different `transformers` versions:

```
pip install -r requirements_sam.txt   # only for segmentation
pip install -r requirements.txt       # everything else
```

`facebook/sam3` is gated on Hugging Face (request access, then `hf auth login`).
The trained weights (lynx and turtle `best.pt`) are attached to the GitHub release.

## Quick test on the sample photos

Salamanders and lizards need no trained model, only the masks (already in `samples/segmented`):

```
python make_submission.py --data samples --seg samples/segmented --out demo \
    --datasets SalamanderID2025 TexasHornedLizards
```

`demo/submission.csv` should group the photos like `samples/expected_clusters.csv`
(cluster numbers differ, the groups are the same). It runs on CPU too, only slower.
To make the masks yourself:

```
python segmentation/segment_sam3.py --data samples --out samples/segmented
```

## Full pipeline

```
python segmentation/segment_sam3.py --data <data> --out <data>/segmented --datasets SalamanderID2025 TexasHornedLizards
cd training
python lynx_train.py --data <data>/images/LynxID2025/train --metadata <data>/metadata.csv --backgrounds <bg photos> --out runs/lynx
python turtle_train.py --data <data> --out runs/turtle
cd ..
python make_submission.py --data <data> --seg <data>/segmented --out final \
    --lynx-ckpt training/runs/lynx/best.pt --turtle-ckpt training/runs/turtle/best.pt
```

Leaky variant: `--lynx-ckpt <czechlynx_pretrain best.pt> --salamander-window 12`.

Matching all salamander and lizard pairs takes a few hours on a GPU; the match counts are cached
in the output folder, so changing a threshold afterwards is fast.
