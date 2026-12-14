"""Fine-tune MegaDescriptor-L-384 on SeaTurtleID2022 with the cone ArcFace loss.

Validation: 44 held-out turtles, leave-one-out retrieval. Photos of the same turtle from the same day
are ignored in the xdate_* metrics (they are near-duplicates from one dive); best.pt is chosen by xdate_mAP.
"""
import argparse
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wandb
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from cone_arcface import ConeArcFaceLoss
from turtle_augment import EvalTransform, TrainAugment
from turtle_model import MEGADESC_DIM, MEGADESC_MEAN, MEGADESC_SIZE, MEGADESC_STD, PlainMegaDescriptor

DATASET = "SeaTurtleID2022"

# turtles photographed on >= 2 days, sorted by photo count, every n-th one
VAL_IDS = ["t003", "t004", "t025", "t037", "t048", "t062", "t064", "t069", "t078", "t086", "t092", "t093",
           "t095", "t108", "t145", "t174", "t203", "t204", "t231", "t245", "t248", "t249", "t271", "t287",
           "t289", "t305", "t314", "t316", "t321", "t328", "t335", "t338", "t352", "t374", "t388", "t413",
           "t423", "t430", "t450", "t514", "t524", "t566", "t568", "t590"]

ORIENT = {"left": 0, "right": 1, "topleft": 2, "topright": 3, "top": 4, "front": 5, "down": 6, "other": 7}


# ---------------------------------------------------------------- data

def load_metadata(data_dir, split="train"):
    meta = pd.read_csv(Path(data_dir) / "metadata.csv")
    return meta[(meta.dataset == DATASET) & (meta.split == split)].reset_index(drop=True)


def split_by_identity(df, val_ids):
    val_names = {v if v.startswith(DATASET) else f"{DATASET}_{v}" for v in val_ids}
    missing = val_names - set(df.identity)
    if missing:
        raise ValueError(f"validation turtles not in metadata: {sorted(missing)}")
    is_val = df.identity.isin(val_names)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


def encode_metadata(train_df, val_df):
    # train turtles get labels 0..N-1 (ArcFace classes), validation turtles N, N+1, ...
    ids = sorted(train_df.identity.unique())
    ids += sorted(set(val_df.identity) - set(ids))
    id2idx = {k: i for i, k in enumerate(ids)}
    all_dates = set(train_df.date.fillna("missing")) | set(val_df.date.fillna("missing"))
    days = {d: i for i, d in enumerate(sorted(all_dates))}

    def enc(df):
        return df.assign(label=df.identity.map(id2idx), day=df.date.fillna("missing").map(days),
                         orient=df.orientation.map(lambda o: ORIENT.get(o, ORIENT["other"])))
    return enc(train_df), enc(val_df)


class TurtleDataset(Dataset):
    def __init__(self, df, data_dir, transform):
        self.df, self.data_dir, self.transform = df.reset_index(drop=True), Path(data_dir), transform
        self.cols = [torch.tensor(self.df[c].to_numpy(), dtype=torch.long) for c in ("label", "orient", "day")]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(self.data_dir / self.df.path[i]).convert("RGB")
        return (self.transform(img), *(c[i] for c in self.cols))


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def build_loaders(args):
    train_df, val_df = encode_metadata(*split_by_identity(load_metadata(args.data), args.val_ids))
    common = dict(num_workers=args.workers, pin_memory=torch.cuda.is_available(),
                  worker_init_fn=seed_worker, persistent_workers=args.workers > 0)
    norm = dict(size=MEGADESC_SIZE, mean=MEGADESC_MEAN, std=MEGADESC_STD)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(TurtleDataset(train_df, args.data, TrainAugment(**norm)), batch_size=args.batch_size,
                              shuffle=True, drop_last=True, generator=g, **common)
    val_loader = DataLoader(TurtleDataset(val_df, args.data, EvalTransform(**norm)), batch_size=args.batch_size,
                            shuffle=False, **common)
    return train_loader, val_loader, train_df, val_df


# ---------------------------------------------------------------- validation

@torch.no_grad()
def embed(model, loader, device, amp):
    model.eval()
    embs, labels, days = [], [], []
    for images, lab, _, day in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            emb = model(images.to(device, non_blocking=True))
        embs.append(F.normalize(emb.float(), dim=-1).cpu())
        labels.append(lab)
        days.append(day)
    return torch.cat(embs), torch.cat(labels), torch.cat(days)


def retrieval(emb, labels, days, cross_day):
    n = len(emb)
    sim = emb @ emb.T
    eye = torch.eye(n, dtype=torch.bool)
    same = labels[:, None] == labels[None, :]
    ignore = eye | (same & (days[:, None] == days[None, :])) if cross_day else eye
    pos = same & ~ignore
    sim = sim.masked_fill(ignore, -float("inf"))
    hits = pos.gather(1, sim.argsort(dim=1, descending=True))
    precision = hits.float().cumsum(dim=1) / torch.arange(1, n + 1)
    ap = (precision * hits).sum(dim=1) / hits.sum(dim=1).clamp(min=1)
    valid = pos.any(dim=1)
    return {"top1": hits[:, 0][valid].float().mean().item(), "top5": hits[:, :5].any(dim=1)[valid].float().mean().item(),
            "mAP": ap[valid].mean().item()}


def validate(model, loader, device, amp):
    emb, labels, days = embed(model, loader, device, amp)
    out = {}
    for prefix, cross_day in (("xdate_", True), ("all_", False)):
        out.update({prefix + k: v for k, v in retrieval(emb, labels, days, cross_day).items()})
    sim = emb @ emb.T
    same = labels[:, None] == labels[None, :]
    other_day = days[:, None] != days[None, :]
    out["pos_sim"] = sim[same & other_day].mean().item()
    out["neg_sim"] = sim[~same].mean().item()
    return out


def print_metrics(head, m):
    print(f"{head} xdate top1 {m['xdate_top1']:.3f}, top5 {m['xdate_top5']:.3f}, mAP {m['xdate_mAP']:.3f} | "
          f"all top1 {m['all_top1']:.3f}, mAP {m['all_mAP']:.3f}")


# ---------------------------------------------------------------- training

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


def save_checkpoint(path, model, criterion, opt, sched, scaler, epoch, step, best_map, args, id2idx, run_id):
    torch.save({"model": model.state_dict(), "criterion": criterion.state_dict(),
                "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "step": step, "best_map": best_map, "args": vars(args),
                "train_id2idx": id2idx, "wandb_id": run_id}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with metadata.csv and images/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-ids", nargs="+", default=VAL_IDS)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--freeze-epochs", type=int, default=1)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-loss", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--margin", type=float, default=28.6, help="degrees")
    ap.add_argument("--scale", type=float, default=30.0)
    ap.add_argument("--subcenter-angle", type=float, default=15.0, help="degrees, 0 = classic ArcFace")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--wandb-project", default="turtle-descriptor")
    ap.add_argument("--wandb-name", default=None)
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    args = ap.parse_args()

    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp

    train_loader, val_loader, train_df, val_df = build_loaders(args)
    num_classes = int(train_df.label.nunique())
    id2idx = dict(zip(train_df.identity, train_df.label))
    print(f"train: {len(train_df)} photos, {num_classes} turtles; val: {len(val_df)} photos, "
          f"{val_df.identity.nunique()} turtles")

    model = PlainMegaDescriptor().to(device)
    criterion = ConeArcFaceLoss(num_classes=num_classes, embedding_size=MEGADESC_DIM, n_conditions=len(ORIENT),
                                free_condition=ORIENT["other"], margin=args.margin, scale=args.scale,
                                max_angle=args.subcenter_angle).to(device)
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": args.lr_backbone},
                             {"params": criterion.parameters(), "lr": args.lr_loss}], weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda(args.epochs * steps_per_epoch, int(args.warmup_epochs * steps_per_epoch)))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    start_epoch, step, best_map, run_id = 0, 0, -1.0, None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        for obj, key in ((model, "model"), (criterion, "criterion"), (opt, "optimizer"),
                         (sched, "scheduler"), (scaler, "scaler")):
            obj.load_state_dict(ckpt[key])
        start_epoch, step, best_map, run_id = ckpt["epoch"] + 1, ckpt["step"], ckpt["best_map"], ckpt["wandb_id"]
        print(f"resumed from {args.resume}, epoch {start_epoch}")

    run = wandb.init(project=args.wandb_project, name=args.wandb_name or out.name, config=vars(args),
                     mode=args.wandb_mode, id=run_id, resume="allow")

    if start_epoch == 0:  # raw MegaDescriptor as a baseline
        metrics = validate(model, val_loader, device, amp)
        run.log({**{f"val/{k}": v for k, v in metrics.items()}, "epoch": -1}, step=0)
        print_metrics("raw MegaDescriptor:", metrics)

    for epoch in range(start_epoch, args.epochs):
        frozen = epoch < args.freeze_epochs
        model.freeze_backbone(frozen)
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for images, labels, orient, _ in train_loader:
            images, labels, orient = images.to(device, non_blocking=True), labels.to(device), orient.to(device)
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
            run.log({"train/loss": loss.item(), "train/acc": acc, "lr/backbone": opt.param_groups[0]["lr"],
                     "lr/loss": opt.param_groups[1]["lr"], "epoch": epoch}, step=step)

        metrics = validate(model, val_loader, device, amp)
        run.log({"train/epoch_loss": loss_sum / seen, "train/epoch_acc": correct / seen,
                 **{f"val/{k}": v for k, v in metrics.items()}, "epoch": epoch}, step=step)
        print_metrics(f"epoch {epoch + 1}/{args.epochs}{' (frozen)' if frozen else ''}: "
                      f"loss {loss_sum / seen:.3f}, acc {correct / seen:.3f} |", metrics)

        if metrics["xdate_mAP"] > best_map:
            best_map = metrics["xdate_mAP"]
            save_checkpoint(out / "best.pt", model, criterion, opt, sched, scaler, epoch, step, best_map,
                            args, id2idx, run.id)
            print(f"  saved best.pt (xdate mAP {best_map:.3f})")
        save_checkpoint(out / "last.pt", model, criterion, opt, sched, scaler, epoch, step, best_map,
                        args, id2idx, run.id)
    run.finish()


if __name__ == "__main__":
    main()
