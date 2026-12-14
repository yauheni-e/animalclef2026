"""Make the Kaggle submission for all four datasets of AnimalCLEF 2026.

  LynxID2025          fine-tuned MiewID (lynx_train.py) -> query expansion -> agglomerative clustering
  SeaTurtleID2022     fine-tuned MegaDescriptor (turtle_train.py) + same-day bonus -> agglomerative clustering
  SalamanderID2025    SAM mask -> aligned crop -> SuperPoint + LightGlue on all pairs -> two-stage clustering
  TexasHornedLizards  SAM mask -> aligned crop -> SuperPoint + LightGlue on all pairs -> agglomerative clustering

Salamanders and lizards need no trained model, only the SAM masks (segmentation/segment_sam3.py).
Match counts are cached in --out, so a second run with other thresholds takes seconds.

Example (only salamanders and lizards, e.g. on the sample photos):
    python make_submission.py --data samples --seg samples/segmented --out demo \
        --datasets SalamanderID2025 TexasHornedLizards
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from sklearn.cluster import AgglomerativeClustering
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).parent / "training"))  # lynx_model.py, turtle_model.py

DATASETS = ["LynxID2025", "SeaTurtleID2022", "SalamanderID2025", "TexasHornedLizards"]


def agglomerative(distance, threshold):
    np.fill_diagonal(distance, 0)
    return AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                   distance_threshold=threshold).fit(distance).labels_


def describe(name, labels):
    sizes = np.bincount(labels)
    print(f"{name}: {len(labels)} photos -> {len(sizes)} clusters, {(sizes == 1).sum()} singletons, "
          f"largest {sorted(sizes.tolist())[-5:][::-1]}")


def load_backbone(model, path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    state = {k: v for k, v in state.items() if k.startswith("backbone.")}
    missing, _ = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"{path} has no weights for {missing[:5]}")
    print(f"loaded {path} (epoch {ckpt.get('epoch')})")
    return model


class Photos(Dataset):
    def __init__(self, files, transform):
        self.files, self.transform = files, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.transform(Image.open(self.files[i]).convert("RGB"))


@torch.no_grad()
def embed(model, files, transform, device, args, fp16=False):
    loader = DataLoader(Photos(files, transform), batch_size=args.batch_size, num_workers=args.workers)
    out = []
    for x in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
            out.append(model(x.to(device)).float().cpu())
    return F.normalize(torch.cat(out), dim=-1).numpy()


def to_tensor(img, mean, std):
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = (arr - np.array(mean, np.float32)) / np.array(std, np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


# ---------------------------------------------------------------- lynx

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def lynx_crop(img, size=512, threshold=12, margin=0.07):
    # lynx photos are already on black background: square crop around the animal
    mask = ndimage.binary_fill_holes(np.asarray(img).max(axis=2) > threshold)
    if not mask.any():
        return img.resize((size, size))
    arr = np.asarray(img).copy()
    arr[~mask] = 0
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(round(max(x1 - x0, y1 - y0) * (1 + 2 * margin)))
    bx, by = int(round((x0 + x1 - side) / 2)), int(round((y0 + y1 - side) / 2))
    out = np.zeros((side, side, 3), dtype=arr.dtype)
    H, W = arr.shape[:2]
    sx0, sy0, sx1, sy1 = max(bx, 0), max(by, 0), min(bx + side, W), min(by + side, H)
    out[sy0 - by:sy1 - by, sx0 - bx:sx1 - bx] = arr[sy0:sy1, sx0:sx1]
    return Image.fromarray(out).resize((size, size), Image.BICUBIC)


def query_expansion(emb, k=3, alpha=3.0, min_sim=0.4):
    """Replace every embedding by a weighted mean of itself and its mutual top-k neighbours."""
    sim = emb @ emb.T
    idx = np.argsort(-sim, axis=1)[:, :k + 1]
    w = np.take_along_axis(sim, idx, axis=1)
    in_topk = np.zeros(sim.shape, dtype=bool)
    np.put_along_axis(in_topk, idx, True, axis=1)
    keep = (w >= min_sim) & in_topk[idx, np.arange(len(emb))[:, None]]
    w = np.where(keep, np.clip(w, 0, None) ** alpha, 0.0)
    new = (w[..., None] * emb[idx]).sum(axis=1)
    return new / np.linalg.norm(new, axis=1, keepdims=True)


def cluster_lynx(test, args, device):
    from lynx_model import PlainMiewID

    if args.lynx_ckpt:
        model = load_backbone(PlainMiewID(pretrained=False), args.lynx_ckpt)
    else:
        print("no --lynx-ckpt, using the original MiewID")
        model = PlainMiewID(pretrained=True)
    model = model.eval().to(device)
    to_input = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    transform = lambda img: to_input(lynx_crop(img))
    # float32 on purpose, MiewID gives NaN embeddings in fp16
    emb = embed(model, [Path(args.data) / p for p in test.path], transform, device, args)
    if args.lynx_qe_k > 0:
        emb = query_expansion(emb, k=args.lynx_qe_k)
    sim = emb @ emb.T
    return agglomerative(np.clip(1.0 - sim, 0, None), args.lynx_threshold)


# ---------------------------------------------------------------- turtles

def letterbox(img, size=384):
    w, h = img.size
    s = size / max(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


def date_bonus(dates, w0, w1):
    """w0 for photos from the same day, w1 for 1-7 days apart."""
    day = (pd.to_datetime(dates, errors="coerce", format="mixed").dt.normalize()
           - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=float)
    diff = np.abs(day[:, None] - day[None, :])
    with np.errstate(invalid="ignore"):
        return w0 * (diff == 0) + w1 * ((diff >= 1) & (diff <= 7))


def cluster_turtles(test, args, device):
    from turtle_model import PlainMegaDescriptor

    if args.turtle_ckpt:
        model = load_backbone(PlainMegaDescriptor(pretrained=False), args.turtle_ckpt)
        transform = lambda img: to_tensor(letterbox(img), (0.5,) * 3, (0.5,) * 3)
    else:
        # original MegaDescriptor with the input of the official starter notebook
        print("no --turtle-ckpt, using the original MegaDescriptor")
        model = PlainMegaDescriptor(pretrained=True)
        transform = lambda img: to_tensor(img.resize((384, 384), Image.BICUBIC), IMAGENET_MEAN, IMAGENET_STD)
    model = model.eval().to(device)
    emb = embed(model, [Path(args.data) / p for p in test.path], transform, device, args, fp16=True)
    sim = emb @ emb.T + date_bonus(test.date, args.turtle_date_w0, args.turtle_date_w1)
    return agglomerative(np.clip(1.0 - sim, 0, None), args.turtle_threshold)


# ---------------------------------------------------------------- local matching (salamanders, lizards)

def pca_angle(mask):
    """Rotation angle that makes the main axis of the mask vertical."""
    ys, xs = np.nonzero(mask)
    step = max(1, len(xs) // 20000)
    cov = np.cov(np.stack([xs[::step], ys[::step]]).astype(np.float64))
    vx, vy = np.linalg.eigh(cov)[1][:, -1]
    angle = 90.0 - np.degrees(np.arctan2(-vy, vx))
    return (angle + 90.0) % 180.0 - 90.0


def mask_box(mask):
    cols, rows = np.flatnonzero(mask.any(axis=0)), np.flatnonzero(mask.any(axis=1))
    return cols[0], rows[0], cols[-1] + 1, rows[-1] + 1


class Matcher:
    def __init__(self, device, max_keypoints=2048, min_score=0.5):
        from lightglue import LightGlue, SuperPoint
        from lightglue.utils import rbd
        self.rbd = rbd
        self.device, self.min_score = device, min_score
        self.extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(device)
        self.matcher = LightGlue(features="superpoint").eval().to(device)

    @torch.no_grad()
    def features(self, img, allowed):
        """SuperPoint features, keypoints outside `allowed` are dropped."""
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(255).to(self.device)
        feats = self.extractor.extract(x)
        kp = feats["keypoints"][0].round().long()
        h, w = allowed.shape
        keep = torch.from_numpy(allowed).to(kp.device)[kp[:, 1].clamp(0, h - 1), kp[:, 0].clamp(0, w - 1)]
        n = kp.shape[0]
        return {k: (v[:, keep] if k != "image_size" and torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == n
                    else v).cpu() for k, v in feats.items()}

    @torch.no_grad()
    def count(self, f0, f1):
        """Number of LightGlue matches with confidence >= min_score."""
        if f0["keypoints"].shape[1] < 2 or f1["keypoints"].shape[1] < 2:
            return 0
        out = self.rbd(self.matcher({"image0": {k: v.to(self.device) for k, v in f0.items()},
                                     "image1": {k: v.to(self.device) for k, v in f1.items()}}))
        return int((out["scores"].cpu().numpy() >= self.min_score).sum())


def match_all(pairs, feats, matcher, cache, ids, save_every):
    """scores[a, b] = best match count over the given feature combinations. Resumable via `cache`."""
    n = len(ids)
    scores, start = np.zeros((n, n), np.int32), 0
    if cache.exists():
        z = np.load(cache)
        if np.array_equal(z["ids"], ids):
            scores, start = z["scores"], int(z["done"])
            print(f"  {cache}: {start} of {len(pairs)} pairs already done")
    t0 = time.time()
    for c in range(start, len(pairs)):
        a, b, combos = pairs[c]
        scores[a, b] = scores[b, a] = max([matcher.count(feats[a][i], feats[b][j]) for i, j in combos], default=0)
        if (c + 1) % save_every == 0:
            np.savez(cache, ids=ids, scores=scores, done=c + 1)
            print(f"  {c + 1}/{len(pairs)} pairs, {(time.time() - t0) / 60:.0f} min", flush=True)
    np.savez(cache, ids=ids, scores=scores, done=len(pairs))
    return scores


def matches_to_distance(scores, t):
    # distance = top - matches, so "mean matches > t" becomes "distance < top - t"
    s = scores.astype(np.float64)
    top = max(s.max(), t) + 1.0
    return top - s, top - t


def allowed_keypoints(img, mask, edge_margin):
    """Inside the eroded mask and not on white highlights of the wet skin."""
    allowed = ndimage.binary_erosion(mask, iterations=edge_margin) if edge_margin > 0 else mask.copy()
    hsv = np.asarray(img.convert("HSV"))
    highlight = (hsv[..., 2] > 230) & (hsv[..., 1] < 40)
    return allowed & ~ndimage.binary_dilation(highlight, iterations=2)


# ---------------------------------------------------------------- salamanders

VIEW = {"top": 0, "right": 1, "left": 2, "bottom": 3}  # missing orientation -> 4


def salamander_mask(path, size):
    if not path.exists():
        return None
    mask = np.asarray(Image.open(path).convert("L")) > 127
    if not mask.any() or mask.shape[::-1] != size:
        return None
    return mask


def salamander_crop(img, mask, max_side=1024, crop_margin=0.15):
    """Crop around the mask, shrink to max_side, rotate the body vertical, black background."""
    if mask is None:
        scale = min(1.0, max_side / max(img.size))
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
        return img, np.ones((img.height, img.width), bool)
    x0, y0, x1, y1 = mask_box(mask)
    dx, dy = int((x1 - x0) * crop_margin), int((y1 - y0) * crop_margin)
    H, W = mask.shape
    x0, y0, x1, y1 = max(x0 - dx, 0), max(y0 - dy, 0), min(x1 + dx, W), min(y1 + dy, H)
    img, mask = img.crop((x0, y0, x1, y1)), mask[y0:y1, x0:x1]
    scale = min(1.0, max_side / max(img.size))
    if scale < 1.0:
        size = (round(img.width * scale), round(img.height * scale))
        img, mask = img.resize(size, Image.BICUBIC), np.asarray(Image.fromarray(mask).resize(size, Image.NEAREST))
    mask = ndimage.binary_fill_holes(mask)
    angle = pca_angle(mask)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=True)
    mask = np.asarray(Image.fromarray(mask).rotate(angle, resample=Image.NEAREST, expand=True))
    arr = np.asarray(img).copy()
    arr[~mask] = 0
    x0, y0, x1, y1 = mask_box(mask)
    return Image.fromarray(arr[y0:y1, x0:x1]), mask[y0:y1, x0:x1]


def body_ends(img, mask, frac, max_side):
    """Both ends of the body (frac of its length), zoomed to max_side. The head is one of them."""
    h = max(1, int(round(img.height * frac)))
    parts = [(img.crop((0, 0, img.width, h)), mask[:h]),
             (img.crop((0, img.height - h, img.width, img.height)), mask[img.height - h:])]
    out = []
    for im, m in parts:
        s = max_side / max(im.size)
        size = (max(1, round(im.width * s)), max(1, round(im.height * s)))
        out.append((im.resize(size, Image.BICUBIC), np.asarray(Image.fromarray(m).resize(size, Image.NEAREST))))
    return out


def salamander_pairs(views, n_pieces):
    """A top photo against a side photo: the side photo is matched with every piece of the top photo
    (whole body and both ends, each also rotated by 180). Otherwise whole vs whole and whole vs rotated."""
    pairs = []
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            a, b = (j, i) if views[i] == 0 and views[j] != 0 else (i, j)
            if views[b] == 0 and views[a] != 0:
                combos = [(0, k) for k in range(n_pieces[b])]
            else:
                combos = [(0, 0), (0, 1)]
            pairs.append((a, b, combos))
    return pairs


def salamander_stage1(scores, views, t_same):
    """Clusters inside every view separately."""
    labels, offset = np.zeros(len(views), int), 0
    for g in np.unique(views):
        idx = np.flatnonzero(views == g)
        if len(idx) == 1:
            lab = np.zeros(1, int)
        else:
            d, thr = matches_to_distance(scores[np.ix_(idx, idx)], t_same)
            lab = agglomerative(d, thr)
        labels[idx] = lab + offset
        offset += lab.max() + 1
    return labels


def salamander_stage2(labels, views, scores, t_cross):
    """Join clusters of different views by their best photo pair, strongest first,
    at most one cluster per view in the result."""
    order = np.argsort(labels, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(labels[order]) != 0])
    s = scores[np.ix_(order, order)]
    cscores = np.maximum.reduceat(np.maximum.reduceat(s, starts, axis=0), starts, axis=1)

    k = labels.max() + 1
    cview = np.zeros(k, int)
    cview[labels] = views
    a, b = np.triu_indices(k, 1)
    keep = (cview[a] != cview[b]) & (cscores[a, b] > t_cross)
    a, b = a[keep], b[keep]
    parent = np.arange(k)
    groups = [{v} for v in cview]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in np.argsort(-cscores[a, b], kind="stable"):
        ra, rb = find(a[i]), find(b[i])
        if ra == rb or groups[ra] & groups[rb]:
            continue
        parent[rb] = ra
        groups[ra] |= groups[rb]
    roots = np.array([find(c) for c in range(k)])
    return np.unique(roots[labels], return_inverse=True)[1]


def cluster_salamanders(test, args, device):
    views = test.orientation.map(VIEW).fillna(4).astype(int).to_numpy()
    ids = test.image_id.to_numpy()
    matcher = Matcher(device)
    feats = []
    for r in test.itertuples():
        photo = Image.open(Path(args.data) / r.path).convert("RGB")
        mask_path = Path(args.seg) / "masks" / Path(r.path).relative_to("images").with_suffix(".png")
        mask = salamander_mask(mask_path, photo.size)
        img, m = salamander_crop(photo, mask)
        parts = [(img, m)]
        if r.orientation == "top" and mask is not None:
            parts += body_ends(img, m, 0.35, 1024)
        f = []
        for pi, pm in parts:
            f.append(matcher.features(pi, allowed_keypoints(pi, pm, 5)))
            rot = pi.rotate(180)
            f.append(matcher.features(rot, allowed_keypoints(rot, pm[::-1, ::-1], 5)))
        feats.append(f)
    pairs = salamander_pairs(views, [len(f) for f in feats])
    print(f"  {len(test)} photos, {len(pairs)} pairs")
    scores = match_all(pairs, feats, matcher, Path(args.out) / "scores_salamanders.npz", ids, args.save_every)

    if args.salamander_window > 0:
        # metadata leak: test image_ids are grouped by individual, so only nearby ids are compared
        scores = scores * (np.abs(ids[:, None] - ids[None, :]) <= args.salamander_window)
        t_same, t_cross = args.salamander_t or (40, 15)
    else:
        t_same, t_cross = args.salamander_t or (50, 25)
    print(f"  T_same {t_same}, T_cross {t_cross}, window {args.salamander_window}")
    labels = salamander_stage1(scores, views, t_same)
    return salamander_stage2(labels, views, scores, t_cross)


# ---------------------------------------------------------------- lizards

def lizard_mask(seg, rel, size):
    """0/255 mask of segment_sam3.py, or a label map where 1 = best object."""
    path = next((p for p in (seg / "masks" / rel, seg / rel) if p.exists()), None)
    if path is None:
        return None
    lab = np.array(Image.open(path).convert("L"))
    mask = lab > 127 if lab.max() == 255 else lab == 1
    if not mask.any():
        return None
    if mask.shape[::-1] != size:
        mask = np.array(Image.fromarray(mask).resize(size, Image.NEAREST))
    return mask


def lizard_crop(photo, mask, max_side=1024, margin=0.03):
    """Rotate the lizard vertical, crop it with a small margin, longer side = max_side."""
    mask = ndimage.binary_fill_holes(mask)
    angle = pca_angle(mask)
    img = photo.rotate(angle, resample=Image.BICUBIC, expand=True)
    m = np.array(Image.fromarray(mask).rotate(angle, resample=Image.NEAREST, expand=True))
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    dy, dx = int((y1 - y0) * margin), int((x1 - x0) * margin)
    y0, y1 = max(y0 - dy, 0), min(y1 + dy, m.shape[0])
    x0, x1 = max(x0 - dx, 0), min(x1 + dx, m.shape[1])
    arr = np.array(img)[y0:y1, x0:x1].copy()
    m = m[y0:y1, x0:x1]
    arr[~m] = 0
    crop = Image.fromarray(arr)
    scale = max_side / max(crop.size)
    size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    return crop.resize(size, Image.BICUBIC), np.array(Image.fromarray(m).resize(size, Image.NEAREST))


def cluster_lizards(test, args, device):
    seg = Path(args.lizard_seg or args.seg)
    matcher = Matcher(device)
    feats, ok = [], []
    for r in test.itertuples():
        photo = Image.open(Path(args.data) / r.path).convert("RGB")
        mask = lizard_mask(seg, Path(r.path).relative_to("images").with_suffix(".png"), photo.size)
        if mask is None:  # no mask -> no matches -> own cluster
            feats.append(None)
            ok.append(False)
            continue
        img, m = lizard_crop(photo, mask)
        allowed = ndimage.binary_erosion(m, iterations=5)
        feats.append([matcher.features(img, allowed),
                      matcher.features(img.rotate(180), allowed[::-1, ::-1].copy())])
        ok.append(True)
    n = len(test)
    # head up or down is unknown: the second photo is also tried rotated by 180
    pairs = [(i, j, [(0, 0), (0, 1)]) for i in range(n) for j in range(i + 1, n) if ok[i] and ok[j]]
    print(f"  {n} photos ({n - sum(ok)} without mask), {len(pairs)} pairs")
    scores = match_all(pairs, feats, matcher, Path(args.out) / "scores_lizards.npz",
                       test.image_id.to_numpy(), args.save_every)
    d, thr = matches_to_distance(scores, args.lizard_t)
    return agglomerative(d, thr)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with metadata.csv and images/")
    ap.add_argument("--seg", default=None, help="output of segment_sam3.py (needed for salamanders and lizards)")
    ap.add_argument("--lizard-seg", default=None, help="other mask folder for the lizards (default: --seg)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--lynx-ckpt", default=None, help="best.pt of lynx_train.py or czechlynx_pretrain.py")
    ap.add_argument("--lynx-threshold", type=float, default=0.80)
    ap.add_argument("--lynx-qe-k", type=int, default=3, help="0 = no query expansion")
    ap.add_argument("--turtle-ckpt", default=None, help="best.pt of turtle_train.py")
    ap.add_argument("--turtle-threshold", type=float, default=0.75)
    ap.add_argument("--turtle-date-w0", type=float, default=0.2, help="similarity bonus, same day")
    ap.add_argument("--turtle-date-w1", type=float, default=0.05, help="similarity bonus, 1-7 days apart")
    ap.add_argument("--salamander-window", type=int, default=0,
                    help="> 0 uses the image_id leak: only pairs at most this many ids apart (we used 12)")
    ap.add_argument("--salamander-t", type=float, nargs=2, default=None, metavar=("T_SAME", "T_CROSS"),
                    help="default 50 25, with the window 40 15")
    ap.add_argument("--lizard-t", type=float, default=120)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=20000, help="save match counts every N pairs")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    meta = pd.read_csv(Path(args.data) / "metadata.csv")
    test_all = meta[meta.split == "test"]

    methods = {"LynxID2025": cluster_lynx, "SeaTurtleID2022": cluster_turtles,
               "SalamanderID2025": cluster_salamanders, "TexasHornedLizards": cluster_lizards}
    parts = []
    for name in args.datasets:
        test = test_all[test_all.dataset == name].reset_index(drop=True)
        if test.empty:
            print(f"{name}: no test photos, skipped")
            continue
        print(f"{name}: {len(test)} test photos")
        labels = methods[name](test, args, device)
        describe(name, labels)
        parts.append(pd.DataFrame({"image_id": test.image_id, "cluster": [f"cluster_{name}_{c}" for c in labels]}))

    sub = pd.concat(parts).set_index("image_id")
    order = [i for i in test_all.image_id if i in sub.index]
    sub = sub.loc[order].reset_index()
    sub.to_csv(out / "submission.csv", index=False)
    print(f"saved {out / 'submission.csv'} ({len(sub)} rows)")


if __name__ == "__main__":
    main()
