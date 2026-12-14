"""Augmentations for SeaTurtleID2022. The photos are already head crops, no segmentation.
No flips: the left and right side of the head look different."""
import random
from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy import ndimage

SIZE = 512
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

P_ROT, ROT_DEG = 0.7, 15
P_CROP, CROP_SCALE = 0.5, (0.7, 1.0)
P_WATER = 0.5
P_COLOR = 0.8
P_HAZE, HAZE_ALPHA = 0.3, (0.1, 0.4)
P_DEGRADE = 0.5
LOWRES_SIDE = (48, 128)
P_GRAY = 0.1
P_ERASE, ERASE_AREA = 0.3, (0.02, 0.12)
WATER_COLORS = [(40, 110, 130), (50, 120, 90), (30, 80, 120), (70, 120, 110)]


def rotate(img, deg):
    # fill the corners with the median border color, not black
    arr = np.asarray(img)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    fill = tuple(int(v) for v in np.median(border, axis=0))
    return img.rotate(deg, resample=Image.BICUBIC, expand=False, fillcolor=fill)


def random_crop(img, scale):
    w, h = img.size
    s = random.uniform(*scale)
    cw, ch = max(1, int(w * np.sqrt(s))), max(1, int(h * np.sqrt(s)))
    x, y = random.randint(0, w - cw), random.randint(0, h - ch)
    return img.crop((x, y, x + cw, y + ch))


def water_cast(img):
    if random.choice(["blue", "green"]) == "blue":
        gains = [random.uniform(0.55, 0.8), random.uniform(0.85, 1.0), random.uniform(1.1, 1.35)]
    else:
        gains = [random.uniform(0.55, 0.8), random.uniform(1.1, 1.3), random.uniform(0.9, 1.1)]
    arr = np.asarray(img).astype(np.float32) * np.array(gains, dtype=np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def color_jitter(img):
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.65, 1.35))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.65, 1.35))
    img = ImageEnhance.Color(img).enhance(random.uniform(0.5, 1.4))
    gamma = random.uniform(0.7, 1.3)
    arr = (np.asarray(img).astype(np.float32) / 255.0) ** gamma
    return Image.fromarray((arr * 255).astype(np.uint8))


def haze(img):
    # turbid water
    alpha = random.uniform(*HAZE_ALPHA)
    flat = Image.new("RGB", img.size, random.choice(WATER_COLORS))
    return Image.blend(img, flat, alpha)


def low_res(img):
    side = random.randint(*LOWRES_SIDE)
    w, h = img.size
    s = side / min(w, h)
    if s >= 1:
        return img
    small = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def gauss_blur(img):
    return img.filter(ImageFilter.GaussianBlur(random.uniform(0.8, 2.5) * max(img.size) / 512))


def motion_blur(img):
    length = max(3, int(random.uniform(5, 15) * max(img.size) / 512))
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    k = ndimage.rotate(k, random.uniform(0, 180), reshape=False, order=1)
    k /= k.sum()
    arr = np.asarray(img).astype(np.float32)
    out = np.stack([ndimage.convolve(arr[..., c], k, mode="reflect") for c in range(3)], -1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def jpeg(img):
    buf = BytesIO()
    img.save(buf, "JPEG", quality=random.randint(20, 60))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def erase(img):
    # bubbles, a fin or a fish in front of the head
    w, h = img.size
    a = random.uniform(*ERASE_AREA)
    r = random.uniform(0.3, 3.3)
    ew, eh = min(w, int(np.sqrt(a * w * h * r))), min(h, int(np.sqrt(a * w * h / r)))
    x, y = random.randint(0, w - ew), random.randint(0, h - eh)
    patch = np.array(random.choice(WATER_COLORS), np.float32) + np.random.normal(0, 12, (eh, ew, 3))
    arr = np.asarray(img).copy()
    arr[y:y + eh, x:x + ew] = np.clip(patch, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def letterbox(img, size=SIZE):
    w, h = img.size
    s = size / max(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


def to_tensor(img, mean=MEAN, std=STD):
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = (arr - np.array(mean, np.float32)) / np.array(std, np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


class TrainAugment:
    def __init__(self, size=SIZE, mean=MEAN, std=STD):
        self.size, self.mean, self.std = size, mean, std

    def __call__(self, img):
        if max(img.size) > self.size:  # work at model size, it is faster
            img = img.copy()
            img.thumbnail((self.size, self.size), Image.BICUBIC)
        if random.random() < P_ROT:
            img = rotate(img, random.uniform(-ROT_DEG, ROT_DEG))
        if random.random() < P_CROP:
            img = random_crop(img, CROP_SCALE)
        if random.random() < P_WATER:
            img = water_cast(img)
        if random.random() < P_COLOR:
            img = color_jitter(img)
        if random.random() < P_HAZE:
            img = haze(img)
        if random.random() < P_DEGRADE:
            img = random.choice([low_res, gauss_blur, motion_blur, jpeg])(img)
        if random.random() < P_GRAY:
            img = ImageOps.grayscale(img).convert("RGB")
        if random.random() < P_ERASE:
            img = erase(img)
        return to_tensor(letterbox(img, self.size), self.mean, self.std)


class EvalTransform:
    def __init__(self, size=SIZE, mean=MEAN, std=STD):
        self.size, self.mean, self.std = size, mean, std

    def __call__(self, img):
        return to_tensor(letterbox(img, self.size), self.mean, self.std)
