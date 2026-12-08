"""Symbol detection: find candidate blobs with OpenCV, classify crops with a small PyTorch CNN
trained on synthetic, augmented symbol images."""
import random
import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

from gen import CLASSES, draw_symbol

CROP = 40


def synth_crop(cls: str, rng: random.Random) -> np.ndarray:
    img = Image.new("L", (CROP, CROP), 255)
    d = ImageDraw.Draw(img)
    r = rng.randint(11, 16)
    for _ in range(rng.randint(0, 2)):  # pipe lines passing through, like on a real sheet
        if rng.random() < 0.5:
            yy = rng.randint(0, CROP); d.line([0, yy, CROP, yy], fill=90, width=2)
        else:
            xx = rng.randint(0, CROP); d.line([xx, 0, xx, CROP], fill=90, width=2)
    d.rectangle([CROP // 2 - 18, CROP // 2 - 18, CROP // 2 + 18, CROP // 2 + 18], fill=255) if rng.random() < 0.7 else None
    draw_symbol(d, cls, CROP // 2 + rng.randint(-2, 2), CROP // 2 + rng.randint(-2, 2), r)
    a = np.array(img.rotate(rng.uniform(-8, 8), fillcolor=255), dtype=np.float32) / 255.0
    a += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 0.05, a.shape).astype(np.float32)
    return np.clip(a, 0, 1)


class SymbolNet(nn.Module):
    def __init__(self, n=len(CLASSES)):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Flatten(), nn.Linear(32 * 10 * 10, 64), nn.ReLU(), nn.Linear(64, n))

    def forward(self, x):
        return self.f(x)


def train(n_per_class=500, epochs=8, seed=0):
    torch.manual_seed(seed); rng = random.Random(seed)
    X, y = [], []
    for ci, c in enumerate(CLASSES):
        for _ in range(n_per_class):
            X.append(synth_crop(c, rng)); y.append(ci)
    X = torch.tensor(np.stack(X))[:, None]; y = torch.tensor(y)
    idx = torch.randperm(len(y)); X, y = X[idx], y[idx]
    split = int(0.8 * len(y))
    m = SymbolNet(); opt = torch.optim.Adam(m.parameters(), 1e-3); lossf = nn.CrossEntropyLoss()
    for _ in range(epochs):
        m.train()
        for i in range(0, split, 64):
            opt.zero_grad(); loss = lossf(m(X[i:i + 64]), y[i:i + 64]); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        acc = (m(X[split:]).argmax(1) == y[split:]).float().mean().item()
    return m, acc


def candidates(gray: np.ndarray):
    """Blobs of symbol size: threshold dark ink, close gaps, keep near-square components ~20-40 px."""
    _, bw = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
    n, _, stats, cent = cv2.connectedComponentsWithStats(bw, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if 18 <= w <= 40 and 18 <= h <= 40 and 0.6 < w / h < 1.6 and area > 60:
            out.append((int(cent[i][0]), int(cent[i][1])))
    return out


def detect(gray: np.ndarray, model: SymbolNet, min_conf=0.8):
    dets = []
    for cx, cy in candidates(gray):
        crop = gray[max(cy - CROP // 2, 0): cy + CROP // 2, max(cx - CROP // 2, 0): cx + CROP // 2]
        if crop.shape != (CROP, CROP):
            continue
        with torch.no_grad():
            p = torch.softmax(model(torch.tensor(crop[None, None] / 255.0, dtype=torch.float32)), 1)[0]
        conf, k = p.max(0)
        if conf.item() >= min_conf:
            dets.append({"cls": CLASSES[k.item()], "x": cx, "y": cy, "conf": round(conf.item(), 3)})
    return dets
