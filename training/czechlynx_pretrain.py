"""Train MiewID-msv3 on the public CzechLynx dataset with classic ArcFace.

LynxID2025 is a subset of CzechLynx, so this model has seen the test lynx. It is the "leaky" lynx
model (allowed by the instructor); the honest one is lynx_train.py.
CzechLynx has no flank labels, so no orientation sub-centers here.
"""
import argparse
import ast
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from PIL import Image, ImageDraw
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import v2

from lynx_model import MIEWID_DIM, PlainMiewID

SIZE = 512
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MARGIN = 0.07
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
UNKNOWN_IDS = {"", "unknown", "nan", "none", "-1", "new"}
Image.MAX_IMAGE_PIXELS = None


# ---------------------------------------------------------------- COCO masks (without pycocotools)

def rle_counts_from_string(s):
    # port of pycocotools rleFrString
    counts, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p, k = p + 1, k + 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def decode_rle(counts, h, w):
    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    flat = np.repeat(values, counts)
    flat = np.pad(flat, (0, max(h * w - len(flat), 0)))[:h * w]
    return flat.reshape(w, h).T


def resize_mask(m, h, w):
    if m.shape == (h, w):
        return m
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127


def decode_mask(value, h, w, root=None):
    """Mask column of the csv (RLE, polygons or a path to a mask image) -> bool mask."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            m = np.asarray(Image.open(Path(root) / value).convert("L")) > 127
            return resize_mask(m, h, w)
    if isinstance(value, dict):
        mh, mw = value["size"]
        counts = value["counts"]
        if isinstance(counts, bytes):
            counts = counts.decode()
        counts = rle_counts_from_string(counts) if isinstance(counts, str) else list(counts)
        return resize_mask(decode_rle(counts, mh, mw), h, w)
    if isinstance(value, (list, tuple)) and len(value):
        polys = value if isinstance(value[0], (list, tuple)) else [value]
        canvas = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(canvas)
        for poly in polys:
            if len(poly) >= 6:
                draw.polygon([(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly) - 1, 2)], fill=1)
        return np.asarray(canvas) > 0
    return None


# ---------------------------------------------------------------- preprocessing (same crop as lynx_train.py)

def square_box(mask, margin=MARGIN):
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(round(max(x1 - x0, y1 - y0) * (1 + 2 * margin)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return int(round(cx - side / 2)), int(round(cy - side / 2)), side


def crop_square(arr, x0, y0, side):
    out = np.zeros((side, side) + arr.shape[2:], dtype=arr.dtype)
    H, W = arr.shape[:2]
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, W), min(y0 + side, H)
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = arr[sy0:sy1, sx0:sx1]
    return out


def lynx_on_black(img, mask, size=SIZE):
    if mask is None or not mask.any():
        return None
    mask = ndimage.binary_fill_holes(mask)
    arr = np.asarray(img).copy()
    arr[~mask] = 0
    x0, y0, side = square_box(mask)
    return Image.fromarray(crop_square(arr, x0, y0, side)).resize((size, size), Image.BICUBIC)


train_transform = v2.Compose([
    v2.ToImage(),
    v2.RandomResizedCrop(SIZE, scale=(0.7, 1.0), ratio=(0.9, 1.1), antialias=True),
    v2.RandomRotation(10),
    v2.RandomApply([v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02)], p=0.5),
    v2.RandomGrayscale(p=0.2),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])

eval_transform = v2.Compose([v2.ToImage(), v2.Resize((SIZE, SIZE), antialias=True),
                             v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])


# ---------------------------------------------------------------- data

def find_csv(root, name):
    found = sorted(Path(root).rglob(name), key=lambda p: len(p.parts))
    if not found:
        raise FileNotFoundError(f"{name} not found under {root}")
    return found[0]


def resolve_files(df, root):
    """Find every photo of the csv under root (by path, or by its last 3/2/1 path parts)."""
    root = Path(root)
    index = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS:
            parts = [x.lower() for x in p.parts]
            for k in (3, 2, 1):
                index.setdefault(tuple(parts[-k:]), []).append(p)

    def find(rel):
        direct = root / rel
        if direct.exists():
            return direct
        parts = [x.lower() for x in Path(str(rel).replace("\\", "/")).parts]
        for k in (3, 2, 1):
            hits = index.get(tuple(parts[-k:]), [])
            if len(hits) == 1:
                return hits[0]
        return None

    files = df.path.map(find)
    print(f"photos found: {int(files.notna().sum())} of {len(df)}")
    return df.assign(file=files).dropna(subset=["file"])


def load_czechlynx(root, synthetic=False):
    frames = [pd.read_csv(find_csv(root, "CzechLynxDataset-Metadata-Real.csv"))]
    if synthetic:
        frames.append(pd.read_csv(find_csv(root, "CzechLynxDataset-Metadata-Synthetic.csv")))
    df = pd.concat(frames).reset_index(drop=True)
    df["row"] = np.arange(len(df))
    df["identity"] = df["unique_name"].astype(str).str.strip()
    df = df[~df.identity.str.lower().isin(UNKNOWN_IDS) & df["unique_name"].notna()]
    df = df[df["mask"].notna()]
    return resolve_files(df, root).reset_index(drop=True)


class CzechLynxDataset(Dataset):
    """Crops are made once and cached as jpeg in `cache`."""

    def __init__(self, df, root, cache, transform):
        self.df = df.reset_index(drop=True)
        self.root, self.cache, self.transform = Path(root), Path(cache), transform
        self.labels = torch.tensor(self.df.label.to_numpy())

    def __len__(self):
        return len(self.df)

    def load(self, i):
        r = self.df.iloc[i]
        f = self.cache / f"{r.row:06d}_{Path(r.path).stem}.jpg"
        if f.exists():
            try:
                return Image.open(f).convert("RGB")
            except OSError:  # half-written file from a killed job
                pass
        img = Image.open(r.file).convert("RGB")
        out = lynx_on_black(img, decode_mask(r["mask"], img.height, img.width, self.root))
        if out is None:
            out = img.resize((SIZE, SIZE))
        tmp = f.with_suffix(f".tmp{random.randrange(10 ** 9)}.jpg")
        out.save(tmp, quality=95)
        tmp.replace(f)
        return out

    def __getitem__(self, i):
        return self.transform(self.load(i)), self.labels[i]


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(ds, args, train=False, generator=None):
    return DataLoader(ds, batch_size=args.batch_size, shuffle=train, drop_last=train, generator=generator,
                      num_workers=args.workers, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker, persistent_workers=train and args.workers > 0)


def epoch_subset(df, max_per_identity, rng):
    if max_per_identity <= 0:
        return df
    shuffled = df.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    return shuffled.groupby("label").head(max_per_identity).sort_index()


# ---------------------------------------------------------------- loss and training

class ArcFace(nn.Module):
    """Classic ArcFace, margin in degrees (same as ConeArcFaceLoss with max_angle=0)."""

    def __init__(self, num_classes, embedding_size, margin=28.6, scale=30.0, eps=1e-6):
        super().__init__()
        self.margin, self.scale, self.eps = math.radians(margin), scale, eps
        self.centers = nn.Parameter(F.normalize(torch.randn(num_classes, embedding_size), dim=1))

    def cosines(self, emb):
        return (F.normalize(emb, dim=1) @ F.normalize(self.centers, dim=1).T).clamp(-1 + self.eps, 1 - self.eps)

    def get_logits(self, emb):
        return self.scale * self.cosines(emb)

    def forward(self, emb, labels):
        cos = self.cosines(emb)
        target = torch.cos(torch.acos(cos.gather(1, labels[:, None])) + self.margin)
        return F.cross_entropy(cos.scatter(1, labels[:, None], target) * self.scale, labels)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_lambda(total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return f


@torch.no_grad()
def embed(model, dl, device, amp):
    model.eval()
    embs, labels = [], []
    for images, lab in dl:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            emb = model(images.to(device, non_blocking=True))
        embs.append(emb.float().cpu())
        labels.append(lab)
    return torch.cat(embs), torch.cat(labels)


def retrieval_metrics(emb, labels):
    n = len(emb)
    sim = emb @ emb.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(n, dtype=torch.bool)
    pos_sim, neg_sim = sim[same & ~eye].mean().item(), sim[~same].mean().item()
    sim = sim.masked_fill(eye, -float("inf"))
    same = same & ~eye
    valid = same.any(dim=1)
    hits = same.gather(1, sim.argsort(dim=1, descending=True))
    precision = hits.float().cumsum(dim=1) / torch.arange(1, n + 1)
    ap = (precision * hits).sum(dim=1) / hits.sum(dim=1).clamp(min=1)
    return {"top1": hits[:, 0][valid].float().mean().item(), "top5": hits[:, :5].any(dim=1)[valid].float().mean().item(),
            "mAP": ap[valid].mean().item(), "pos_sim": pos_sim, "neg_sim": neg_sim}


def save_checkpoint(path, model, criterion, opt, sched, scaler, epoch, step, best_map, args, id2idx, run_id):
    torch.save({"model": model.state_dict(), "criterion": criterion.state_dict(),
                "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "step": step, "best_map": best_map, "args": vars(args),
                "train_id2idx": id2idx, "wandb_id": run_id}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CzechLynx root (csv files + photos)")
    ap.add_argument("--cache", required=True, help="folder for the 512 px crops")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--min-images", type=int, default=2)
    ap.add_argument("--max-per-identity", type=int, default=0, help="0 = all photos every epoch")
    ap.add_argument("--val-ids", type=int, default=20, help="number of random individuals for validation")
    ap.add_argument("--val-max", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--freeze-epochs", type=int, default=1)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--lr-loss", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--margin", type=float, default=28.6)
    ap.add_argument("--scale", type=float, default=30.0)
    ap.add_argument("--val-every", type=int, default=0, help="also validate every N steps")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--wandb-project", default="lynx-descriptor")
    ap.add_argument("--wandb-name", default=None)
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    args = ap.parse_args()

    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    model = PlainMiewID().to(device)

    df = load_czechlynx(args.data, args.synthetic)
    counts = df.identity.value_counts()
    df = df[df.identity.isin(counts[counts >= args.min_images].index)].reset_index(drop=True)
    rng = np.random.default_rng(args.seed)
    val_ids = set(rng.choice(sorted(df.identity.unique()), size=args.val_ids, replace=False))
    val_df = df[df.identity.isin(val_ids)]
    val_df = val_df.sample(frac=1.0, random_state=args.seed).groupby("identity").head(args.val_max)
    val_df = val_df.sort_values("row").reset_index(drop=True)
    pd.Series(sorted(val_ids), name="identity").to_csv(out / "val_identities.csv", index=False)
    train_df = df[~df.identity.isin(val_ids)].reset_index(drop=True)
    id2idx = {k: i for i, k in enumerate(sorted(train_df.identity.unique()))}
    train_df["label"] = train_df.identity.map(id2idx)
    val_df["label"] = val_df.identity.map({k: i for i, k in enumerate(sorted(val_ids))})
    print(f"train: {len(train_df)} photos, {len(id2idx)} individuals; val: {len(val_df)} photos, {len(val_ids)} individuals")

    val_loader = make_loader(CzechLynxDataset(val_df, args.data, args.cache, eval_transform), args)
    train_ds = CzechLynxDataset(train_df, args.data, args.cache, train_transform)
    steps_per_epoch = len(epoch_subset(train_df, args.max_per_identity, np.random.default_rng(0))) // args.batch_size

    criterion = ArcFace(len(id2idx), MIEWID_DIM, margin=args.margin, scale=args.scale).to(device)
    opt = torch.optim.AdamW(model.param_groups(lr_backbone=args.lr_backbone)
                            + [{"params": criterion.parameters(), "lr": args.lr_loss}],
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda(args.epochs * steps_per_epoch, int(args.warmup_epochs * steps_per_epoch)))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    start_epoch, step, best_map, run_id = 0, 0, -1.0, None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        criterion.load_state_dict(ckpt["criterion"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch, step, best_map, run_id = ckpt["epoch"] + 1, ckpt["step"], ckpt["best_map"], ckpt["wandb_id"]
        print(f"resumed from {args.resume}, epoch {start_epoch}")

    run = wandb.init(project=args.wandb_project, name=args.wandb_name or out.name, config=vars(args),
                     mode=args.wandb_mode, id=run_id, resume="allow")

    def validate(epoch):
        nonlocal best_map
        emb, labels = embed(model, val_loader, device, amp)
        logs = {f"val/{k}": v for k, v in retrieval_metrics(emb, labels).items()}
        run.log({**logs, "epoch": epoch}, step=step)
        print(f"  step {step} | " + ", ".join(f"{k} {v:.3f}" for k, v in logs.items()), flush=True)
        if logs["val/mAP"] > best_map:
            best_map = logs["val/mAP"]
            save_checkpoint(out / "best.pt", model, criterion, opt, sched, scaler, epoch, step, best_map,
                            args, id2idx, run.id)
        model.train()

    if start_epoch == 0 and step == 0:
        validate(-1)  # raw MiewID

    for epoch in range(start_epoch, args.epochs):
        frozen = epoch < args.freeze_epochs
        model.freeze_backbone(frozen)
        model.train()
        sub = epoch_subset(train_df, args.max_per_identity, np.random.default_rng(args.seed + epoch))
        dl = make_loader(Subset(train_ds, sub.index.tolist()), args, train=True,
                         generator=torch.Generator().manual_seed(args.seed + epoch))
        loss_sum, correct, seen = 0.0, 0, 0
        for images, labels in dl:
            images, labels = images.to(device, non_blocking=True), labels.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                emb = model(images)
            emb = emb.float()
            loss = criterion(emb, labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            with torch.no_grad():
                acc = (criterion.get_logits(emb).argmax(dim=1) == labels).float().mean().item()
            loss_sum, correct, seen = loss_sum + loss.item() * len(labels), correct + acc * len(labels), seen + len(labels)
            run.log({"train/loss": loss.item(), "train/acc": acc, "lr/backbone": opt.param_groups[0]["lr"],
                     "lr/loss": opt.param_groups[-1]["lr"], "epoch": epoch}, step=step)
            if args.val_every and step % args.val_every == 0:
                validate(epoch)

        print(f"epoch {epoch + 1}/{args.epochs}{' (frozen)' if frozen else ''}: "
              f"loss {loss_sum / max(seen, 1):.3f}, acc {correct / max(seen, 1):.3f}")
        validate(epoch)
        save_checkpoint(out / "last.pt", model, criterion, opt, sched, scaler, epoch, step, best_map,
                        args, id2idx, run.id)
    run.finish()


if __name__ == "__main__":
    main()
