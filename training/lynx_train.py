"""Fine-tune MiewID-msv3 on LynxID2025 with the cone ArcFace loss (orientation sub-centers)."""
import argparse
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wandb
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from cone_arcface import ConeArcFaceLoss
from lynx_model import MIEWID_DIM, PlainMiewID

SIZE = 512
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DATASET = "LynxID2025"
VAL_IDS = ["29", "36", "84", "88", "95", "97"]
ORIENT = {"left": 0, "right": 1, "front": 2, "back": 3, "unknown": 4}

BLACK_THRESHOLD = 12  # jpeg black is not exactly 0
MARGIN = 0.07


# ---------------------------------------------------------------- preprocessing
# Lynx photos are already segmented (lynx on black), we only crop a square around the animal.

def animal_mask(img, threshold=BLACK_THRESHOLD):
    bright = np.asarray(img).max(axis=2) > threshold
    return ndimage.binary_fill_holes(bright)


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


def preprocess(img, size=SIZE):
    mask = animal_mask(img)
    if not mask.any():
        return None
    x0, y0, side = square_box(mask)
    arr = np.asarray(img).copy()
    arr[~mask] = 0
    return Image.fromarray(crop_square(arr, x0, y0, side)).resize((size, size), Image.BICUBIC)


# ---------------------------------------------------------------- augmentations

def load_backgrounds(folder):
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise FileNotFoundError(f"no background images in {folder}")
    return files


def random_background(files, size, gray):
    bg = Image.open(random.choice(files)).convert("RGB")
    s = random.uniform(0.3, 1.0) * min(bg.size)
    x, y = random.uniform(0, bg.width - s), random.uniform(0, bg.height - s)
    bg = bg.crop((int(x), int(y), int(x + s), int(y + s))).resize((size, size), Image.BICUBIC)
    return bg.convert("L").convert("RGB") if gray else bg


def composite(fg, bg, mask, feather=2.0):
    alpha = mask.filter(ImageFilter.GaussianBlur(feather)) if feather > 0 else mask
    return Image.composite(fg, bg, alpha)


def add_occluders(img, mask, bg_files, gray, max_strips=2):
    """Thin strips of background texture over the lynx (branches)."""
    size = img.width
    ys, xs = np.nonzero(np.asarray(mask) > 0)
    if len(xs) == 0:
        return img
    tex = random_background(bg_files, size, gray)
    strips = Image.new("L", (size, size), 0)
    for _ in range(random.randint(1, max_strips)):
        i = random.randrange(len(xs))
        length, width = random.uniform(0.3, 0.7) * size, random.uniform(0.01, 0.03) * size
        strip = Image.new("L", (int(length), max(int(width), 2)), 255)
        strip = strip.rotate(random.uniform(0, 180), expand=True, resample=Image.BILINEAR)
        strips.paste(strip, (int(xs[i] - strip.width / 2), int(ys[i] - strip.height / 2)), strip)
    return Image.composite(tex, img, strips)


def cut_trunk(img, mask, width=(0.08, 0.25), tilt=10):
    """Cut a vertical band out of the lynx (as if a tree stands in front of it).
    Skipped when the mask already has several pieces."""
    m = np.asarray(mask) > 0
    ys, xs = np.nonzero(m)
    _, n_pieces = ndimage.label(m)
    if len(xs) == 0 or n_pieces > 1:
        return img, mask
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w = (x1 - x0) * random.uniform(*width)
    cx = x0 + (x1 - x0) * random.uniform(0.25, 0.75)
    band = Image.new("L", (int(w), int(3 * (y1 - y0 + 1))), 255)
    band = band.rotate(random.uniform(-tilt, tilt), expand=True, resample=Image.BILINEAR)
    cut = Image.new("L", mask.size, 0)
    cut.paste(band, (int(cx - band.width / 2), int((y0 + y1) / 2 - band.height / 2)), band)
    keep = m & (np.asarray(cut) < 128)
    arr = np.asarray(img).copy()
    arr[~keep] = 0
    return Image.fromarray(arr), Image.fromarray(keep.astype(np.uint8) * 255)


def color_cast(img):
    """Dusk / bad white balance: washed out colors, green-teal or red-magenta tint, darker."""
    a = np.asarray(img).astype(np.float32)
    gray = a.mean(axis=2, keepdims=True)
    a = gray + (a - gray) * random.uniform(0.1, 0.5)
    if random.random() < 0.5:
        tint = [random.uniform(0.55, 0.85), random.uniform(0.9, 1.05), random.uniform(0.85, 1.1)]
    else:
        tint = [random.uniform(1.0, 1.2), random.uniform(0.6, 0.85), random.uniform(0.75, 1.0)]
    a = a * np.array(tint)
    mean = a.mean()
    a = mean + (a - mean) * random.uniform(0.6, 0.9)
    a = a * random.uniform(0.35, 0.75)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def overexpose(img, mask):
    """Brighter image, sometimes with a flash hotspot; only the brightest 3-20% of the lynx clip."""
    a = np.asarray(img).astype(np.float32)
    if random.random() < 0.5:
        h, w = a.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy, r = random.uniform(0, w), random.uniform(0, h), random.uniform(0.3, 0.7) * w
        a = a * (1 + 0.5 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2)))[..., None]
    lynx = a.max(axis=2)[np.asarray(mask) > 0]
    ref = np.percentile(lynx, random.uniform(80, 97)) if len(lynx) else 255.0
    a = a * min(255.0 / max(ref, 1.0), 2.5)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def add_grass(img, mask, gray, n=(5, 15)):
    """A few thin grass blades in front of the lynx (drawn only inside the mask)."""
    m = np.asarray(mask) > 0
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return img
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    layer = img.copy()
    draw = ImageDraw.Draw(layer)
    for _ in range(random.randint(*n)):
        x = random.uniform(x0, x1)
        y = random.uniform(y1 - 0.2 * (y1 - y0), y1 + 0.1 * (y1 - y0))
        length = random.uniform(0.3, 0.8) * (y1 - y0)
        bend, lean = random.uniform(-0.3, 0.3), random.uniform(-0.25, 0.25)
        pts = [(x + (lean * t + bend * t * t) * length, y - t * length) for t in np.linspace(0, 1, 8)]
        g = random.randint(110, 200)
        color = (g, g, g) if gray else (random.randint(90, 170), random.randint(120, 200), random.randint(30, 90))
        draw.line(pts, fill=color, width=random.randint(1, 3))
    return Image.composite(layer, img, mask)


def is_night(img, mask, tol=3.0):
    """IR night photo: R, G and B are almost equal on the animal."""
    a = np.asarray(img).astype(np.float32)[np.asarray(mask) > 0]
    if len(a) == 0:
        return False
    return float(np.abs(a[:, 0] - a[:, 1]).mean() + np.abs(a[:, 1] - a[:, 2]).mean()) < tol


def image_stats(img, mask):
    """Overexposure, brightness, sharpness and noise of the lynx pixels,
    used to skip augmentations the photo already has."""
    m = np.asarray(mask) > 0
    inner = ndimage.binary_erosion(m, iterations=4)
    if inner.sum() < 100:
        return {"clipped": 0.0, "brightness": 128.0, "sharpness": 10.0, "noise": 0.0}
    a = np.asarray(img).astype(np.float32)
    luma = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lap = ndimage.laplace(ndimage.gaussian_filter(luma, 1.0))[inner].var()
    residual = (luma - ndimage.median_filter(luma, 3))[inner]
    return {
        "clipped": float((a.max(axis=2)[m] >= 240).mean()),
        "brightness": float(np.median(luma[m])),
        "sharpness": float(lap / max(luma[inner].std(), 1.0)),
        "noise": float(1.4826 * np.median(np.abs(residual - np.median(residual)))),
    }


class TrainAugment:
    def __init__(self, background_dir=None, size=SIZE, p_background=0.5, p_trunk=0.2, p_occluder=0.2,
                 p_grayscale=0.3, p_cast=0.15, p_overexpose=0.1, p_color=0.4, p_degrade=0.4,
                 max_clipped=0.05, max_brightness=180, min_brightness=60, min_sharpness=1.0, max_noise=3.0):
        self.bg_files = load_backgrounds(background_dir) if background_dir else []
        self.size = size
        self.p_background, self.p_occluder, self.p_trunk = p_background, p_occluder, p_trunk
        self.p_grayscale, self.p_cast, self.p_overexpose = p_grayscale, p_cast, p_overexpose
        self.p_color, self.p_degrade = p_color, p_degrade
        self.max_clipped, self.max_brightness, self.min_brightness = max_clipped, max_brightness, min_brightness
        self.min_sharpness, self.max_noise = min_sharpness, max_noise

        self.geometry = v2.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1))
        jitter = dict(contrast=0.3, saturation=0.2, hue=0.02)
        self.color = v2.ColorJitter(brightness=(0.7, 1.3), **jitter)
        self.color_dark = v2.ColorJitter(brightness=(1.0, 1.3), **jitter)
        self.color_bright = v2.ColorJitter(brightness=(0.7, 1.0), **jitter)
        self.blur = v2.GaussianBlur(kernel_size=9, sigma=(0.5, 2.0))
        self.jpeg = v2.JPEG(quality=(30, 80))
        self.to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
        self.normalize = v2.Normalize(MEAN, STD)

    def low_resolution(self, img):
        small = int(self.size * random.uniform(0.3, 0.6))
        return img.resize((small, small), Image.BILINEAR).resize((self.size, self.size), Image.BILINEAR)

    @staticmethod
    def sensor_noise(img, sigma=8.0):
        a = np.asarray(img).astype(np.float32) + np.random.normal(0, sigma, (img.height, img.width, 1))
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))

    def degrade(self, img, stats):
        # at most one degradation, not the one the photo already has
        if random.random() >= self.p_degrade:
            return img
        options = [self.jpeg]
        if stats["sharpness"] >= self.min_sharpness:
            options += [self.blur, self.low_resolution]
        if stats["noise"] <= self.max_noise:
            options.append(self.sensor_noise)
        return random.choice(options)(img)

    def augment_pil(self, img):
        mask = Image.fromarray(animal_mask(img).astype(np.uint8) * 255)
        gray = is_night(img, mask)
        stats = image_stats(img, mask)
        dark = stats["brightness"] < self.min_brightness
        bright = stats["clipped"] > self.max_clipped or stats["brightness"] > self.max_brightness

        img, m = self.geometry(img, tv_tensors.Mask(torch.from_numpy(np.array(mask))[None]))
        mask = Image.fromarray(m[0].numpy())

        if random.random() < self.p_trunk:
            img, mask = cut_trunk(img, mask)
        if self.bg_files and random.random() < self.p_background:
            img = composite(img, random_background(self.bg_files, self.size, gray), mask)
        if random.random() < self.p_occluder:
            if self.bg_files and random.random() < 0.5:
                img = add_occluders(img, mask, self.bg_files, gray)
            else:
                img = add_grass(img, mask, gray)

        if random.random() < self.p_color:
            img = (self.color_dark if dark else self.color_bright if bright else self.color)(img)
        r = random.random()
        if r < self.p_grayscale:
            img = img.convert("L").convert("RGB")
        elif r < self.p_grayscale + self.p_cast:
            if not gray and not dark:
                img = color_cast(img)
        elif r < self.p_grayscale + self.p_cast + self.p_overexpose:
            if not bright:
                img = overexpose(img, mask)
        return self.degrade(img, stats)

    def __call__(self, img):
        return self.normalize(self.to_tensor(self.augment_pil(img)))


class EvalTransform:
    def __init__(self, size=SIZE):
        self.t = v2.Compose([v2.ToImage(), v2.Resize(size, antialias=True),
                             v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])

    def __call__(self, img):
        return self.t(img)


# ---------------------------------------------------------------- data

def orient_code(value):
    return ORIENT.get(value, ORIENT["unknown"]) if isinstance(value, str) else ORIENT["unknown"]


def encode_metadata(df):
    id2idx = {k: i for i, k in enumerate(sorted(df.identity.dropna().unique()))}
    return df.assign(label=df.identity.map(id2idx).fillna(-1).astype(int),
                     orient=df.orientation.map(orient_code))


def identity_name(value):
    value = str(value)
    return value if value.startswith(DATASET) else f"{DATASET}_lynx_{int(value):02d}"


def load_metadata(metadata_csv, split="train"):
    df = pd.read_csv(metadata_csv)
    return df[(df.dataset == DATASET) & (df.split == split)].reset_index(drop=True)


def split_by_identity(df, val_ids):
    val_names = {identity_name(v) for v in val_ids}
    missing = val_names - set(df.identity)
    if missing:
        raise ValueError(f"validation identities not in metadata: {sorted(missing)}")
    is_val = df.identity.isin(val_names)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


def index_images(data_dir):
    index = {}
    for p in Path(data_dir).rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS:
            index.setdefault(p.stem, p)
    return index


def attach_files(df, index):
    files = df.path.map(lambda s: index.get(Path(s).stem))
    if files.isna().any():
        print(f"warning: {int(files.isna().sum())} of {len(df)} images not found, skipped")
    return df.assign(file=files).dropna(subset=["file"]).reset_index(drop=True)


class LynxDataset(Dataset):
    def __init__(self, df, transform, size=SIZE):
        self.files = df.file.tolist()
        self.labels = torch.tensor(df.label.to_numpy(), dtype=torch.long)
        self.orient = torch.tensor(df.orient.to_numpy(), dtype=torch.long)
        self.transform, self.size = transform, size

    def __len__(self):
        return len(self.files)

    def load(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        if img.size != (self.size, self.size):
            crop = preprocess(img, self.size)
            img = crop if crop is not None else img.resize((self.size, self.size))
        return img

    def __getitem__(self, i):
        return self.transform(self.load(i)), self.labels[i], self.orient[i]


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def build_loaders(args):
    df = load_metadata(args.metadata)
    train_df, val_df = split_by_identity(df, args.val_ids)
    index = index_images(args.data)
    train_df, val_df = attach_files(train_df, index), attach_files(val_df, index)
    train_df, val_df = encode_metadata(train_df), encode_metadata(val_df)

    g = torch.Generator().manual_seed(args.seed)
    common = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=torch.cuda.is_available(),
                  worker_init_fn=seed_worker, persistent_workers=args.workers > 0)
    train_loader = DataLoader(LynxDataset(train_df, TrainAugment(args.backgrounds)),
                              shuffle=True, drop_last=True, generator=g, **common)
    val_loader = DataLoader(LynxDataset(val_df, EvalTransform()), shuffle=False, **common)
    return train_loader, val_loader, train_df, val_df


def summary(name, df):
    counts = df.identity.value_counts()
    print(f"{name}: {len(df)} images, {len(counts)} individuals, "
          f"per individual min {counts.min()} / median {int(counts.median())} / max {counts.max()}")


# ---------------------------------------------------------------- training

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_lambda(total_steps, warmup_steps):
    # linear warmup, then cosine decay
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return f


@torch.no_grad()
def embed(model, loader, device, amp):
    model.eval()
    embs, labels = [], []
    for images, lab, _ in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            emb = model(images.to(device, non_blocking=True))
        embs.append(emb.float().cpu())
        labels.append(lab)
    return torch.cat(embs), torch.cat(labels)


def retrieval_metrics(emb, labels):
    """Leave-one-out retrieval on the validation individuals."""
    n = len(emb)
    sim = emb @ emb.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(n, dtype=torch.bool)
    pos_sim = sim[same & ~eye].mean().item()
    neg_sim = sim[~same].mean().item()

    sim = sim.masked_fill(eye, -float("inf"))
    same = same & ~eye
    valid = same.any(dim=1)
    hits = same.gather(1, sim.argsort(dim=1, descending=True))
    precision = hits.float().cumsum(dim=1) / torch.arange(1, n + 1)
    ap = (precision * hits).sum(dim=1) / hits.sum(dim=1).clamp(min=1)
    return {"top1": hits[:, 0][valid].float().mean().item(),
            "top5": hits[:, :5].any(dim=1)[valid].float().mean().item(),
            "mAP": ap[valid].mean().item(), "pos_sim": pos_sim, "neg_sim": neg_sim}


def save_checkpoint(path, model, criterion, opt, sched, scaler, epoch, step, best_map, args, id2idx, run_id):
    torch.save({"model": model.state_dict(), "criterion": criterion.state_dict(),
                "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "step": step, "best_map": best_map, "args": vars(args),
                "train_id2idx": id2idx, "wandb_id": run_id}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with the lynx images")
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--backgrounds", default=None, help="folder with background photos")
    ap.add_argument("--val-ids", nargs="+", default=VAL_IDS)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--freeze-epochs", type=int, default=2)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-loss", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--margin", type=float, default=28.6, help="degrees")
    ap.add_argument("--scale", type=float, default=30.0)
    ap.add_argument("--subcenter-angle", type=float, default=15.0, help="degrees, 0 = classic ArcFace")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--wandb-project", default="lynx-descriptor")
    ap.add_argument("--wandb-name", default=None)
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    args = ap.parse_args()

    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp

    train_loader, val_loader, train_df, val_df = build_loaders(args)
    summary("train", train_df)
    summary("val", val_df)
    num_classes = int(train_df.label.nunique())
    id2idx = dict(zip(train_df.identity, train_df.label))

    model = PlainMiewID().to(device)
    criterion = ConeArcFaceLoss(num_classes=num_classes, embedding_size=MIEWID_DIM, n_conditions=len(ORIENT),
                                free_condition=ORIENT["unknown"], margin=args.margin, scale=args.scale,
                                max_angle=args.subcenter_angle).to(device)
    opt = torch.optim.AdamW(model.param_groups(lr_backbone=args.lr_backbone)
                            + [{"params": criterion.parameters(), "lr": args.lr_loss}],
                            weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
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

    for epoch in range(start_epoch, args.epochs):
        frozen = epoch < args.freeze_epochs  # first epochs: only the class centers learn
        model.freeze_backbone(frozen)
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for images, labels, orient in train_loader:
            images = images.to(device, non_blocking=True)
            labels, orient = labels.to(device), orient.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                emb = model(images)
            emb = emb.float()
            loss = criterion(emb, labels, orient)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1

            with torch.no_grad():
                acc = (criterion.get_logits(emb, orient).argmax(dim=1) == labels).float().mean().item()
            loss_sum += loss.item() * len(labels)
            correct += acc * len(labels)
            seen += len(labels)
            run.log({"train/loss": loss.item(), "train/acc": acc,
                     "lr/backbone": opt.param_groups[0]["lr"], "lr/loss": opt.param_groups[-1]["lr"],
                     "epoch": epoch}, step=step)

        emb, labels = embed(model, val_loader, device, amp)
        metrics = retrieval_metrics(emb, labels)
        run.log({"train/epoch_loss": loss_sum / seen, "train/epoch_acc": correct / seen,
                 **{f"val/{k}": v for k, v in metrics.items()}, "epoch": epoch}, step=step)
        print(f"epoch {epoch + 1}/{args.epochs}{' (frozen)' if frozen else ''}: "
              f"loss {loss_sum / seen:.3f}, acc {correct / seen:.3f} | val top1 {metrics['top1']:.3f}, "
              f"top5 {metrics['top5']:.3f}, mAP {metrics['mAP']:.3f}")

        if metrics["mAP"] > best_map:
            best_map = metrics["mAP"]
            save_checkpoint(out / "best.pt", model, criterion, opt, sched, scaler, epoch, step, best_map,
                            args, id2idx, run.id)
            print(f"  saved best.pt (mAP {best_map:.3f})")
        save_checkpoint(out / "last.pt", model, criterion, opt, sched, scaler, epoch, step, best_map,
                        args, id2idx, run.id)
    run.finish()


if __name__ == "__main__":
    main()
