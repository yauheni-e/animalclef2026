"""Segment the animals with SAM 3, text prompt = species from metadata.csv.

Output keeps the layout of the dataset:
    <out>/images/<rel>.png   animal cut-out (RGBA)
    <out>/masks/<rel>.png    binary mask (0 / 255)
    <out>/metadata.csv       metadata + mask_path, score, n_objects, mask_area, status
Finished images are skipped when the script is started again.
facebook/sam3 is gated on Hugging Face: request access and run `hf auth login` first.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import Sam3Model, Sam3Processor

# prompts that work better than the species name
PROMPT_OVERRIDES = {
    "lizard": "horned lizard",  # plain "lizard" misses the pale lizards
}


def add_prompts(meta):
    # species is empty for SalamanderID2025 train -> use the most common species of the dataset
    species_by_dataset = meta.dropna(subset=["species"]).groupby("dataset").species.agg(lambda s: s.mode()[0])
    species = meta.species.fillna(meta.dataset.map(species_by_dataset))
    meta = meta.assign(prompt=species.replace(PROMPT_OVERRIDES))
    print(meta.groupby("dataset").prompt.unique().to_string())
    return meta


def segment(model, processor, image, prompt, device, threshold):
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    with torch.no_grad():
        outputs = model(**inputs)
    res = processor.post_process_instance_segmentation(
        outputs, threshold=threshold, mask_threshold=0.5,
        target_sizes=inputs.get("original_sizes").tolist())[0]
    if len(res["scores"]) == 0:
        return None, 0.0, 0
    best = int(torch.argmax(res["scores"]))  # one animal per photo
    mask = res["masks"][best].cpu().numpy().astype(bool)
    return mask, float(res["scores"][best]), len(res["scores"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with metadata.csv and images/")
    ap.add_argument("--out", default=None, help="default: <data>-segmented")
    ap.add_argument("--datasets", nargs="+", default=None, help="e.g. SalamanderID2025 (default: all)")
    ap.add_argument("--limit", type=int, default=0, help="images per dataset, for a quick test")
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--model", default="facebook/sam3")
    args = ap.parse_args()

    data = Path(args.data)
    out = Path(args.out) if args.out else data.with_name(data.name + "-segmented")
    meta = add_prompts(pd.read_csv(data / "metadata.csv"))
    if args.datasets:
        meta = meta[meta.dataset.isin(args.datasets)]
    if args.limit:
        meta = meta.groupby("dataset", group_keys=False).head(args.limit)

    out_meta_path = out / "metadata.csv"
    done = {}
    if out_meta_path.exists():
        prev = pd.read_csv(out_meta_path)
        done = {r["image_id"]: r for r in prev.to_dict("records") if r["status"] == "ok"}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {device}, {len(meta)} images, {len(done)} already done")
    processor = Sam3Processor.from_pretrained(args.model)
    # float16 gives NaN masks
    model = Sam3Model.from_pretrained(args.model, torch_dtype=torch.float32).to(device).eval()

    rows = []
    for r in tqdm(meta.to_dict("records")):
        rel = Path(r["path"]).relative_to("images").with_suffix(".png")
        cut_path, mask_path = out / "images" / rel, out / "masks" / rel
        prev = done.get(r["image_id"])
        if prev is not None and cut_path.exists():
            rows.append(prev)
            continue

        row = {**r, "path": f"images/{rel.as_posix()}", "mask_path": f"masks/{rel.as_posix()}",
               "original_path": r["path"]}
        image = Image.open(data / r["path"]).convert("RGB")
        mask, score, n = segment(model, processor, image, r["prompt"], device, args.threshold)
        if mask is None:
            rows.append({**row, "status": "no_object", "score": 0.0, "n_objects": 0, "mask_area": 0.0})
            continue

        cut_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        m8 = mask.astype(np.uint8) * 255
        Image.fromarray(np.dstack([np.array(image), m8]), "RGBA").save(cut_path)
        Image.fromarray(m8).save(mask_path)
        rows.append({**row, "status": "ok", "score": score, "n_objects": n, "mask_area": float(mask.mean())})

        if len(rows) % 500 == 0:
            seen = {x["image_id"] for x in rows}
            rest = [x for k, x in done.items() if k not in seen]
            pd.DataFrame(rows + rest).to_csv(out_meta_path, index=False)

    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_meta_path, index=False)
    print(df.groupby(["dataset", "status"]).size())


if __name__ == "__main__":
    main()
