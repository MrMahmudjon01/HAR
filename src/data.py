"""UCI HAR ma'lumotini yuklash, kishilar bo'yicha ajratish va normalizatsiya.

Barcha massivlar (N, 128, C) shaklida saqlanadi: vaqt birinchi, kanal oxirida.
CNN modellari kerakli (N, C, 128) shaklga o'zlari o'tkazadi (models.py).
"""
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "UCI HAR Dataset"
CACHE = ROOT / "data" / "har_cache.npz"

# 9 ta xom signal (kanal tartibi shu)
SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
# Faqat akselerometr kanallari (body_acc + total_acc), 6 ta
ACC_CHANNELS = [0, 1, 2, 6, 7, 8]

CLASSES = ["Yurish", "Zinadan chiqish", "Zinadan tushish", "O‘tirish", "Turish", "Yotish"]

# Validatsiya uchun train ichidan to'liq ajratiladigan 4 kishi (o'zgarmas)
VAL_SUBJECTS = [7, 17, 23, 28]


def _load_split(split: str):
    folder = DATA_DIR / split / "Inertial Signals"
    X = np.stack(
        [np.loadtxt(folder / f"{s}_{split}.txt", dtype=np.float32) for s in SIGNALS],
        axis=-1,
    )  # (N, 128, 9)
    y = np.loadtxt(DATA_DIR / split / f"y_{split}.txt", dtype=np.int64) - 1  # 1–6 → 0–5
    subj = np.loadtxt(DATA_DIR / split / f"subject_{split}.txt", dtype=np.int64)
    return X, y, subj


def load_raw():
    """Xom ma'lumot (keshdan, bo'lmasa txt fayllardan)."""
    if CACHE.exists():
        d = np.load(CACHE)
        return {k: d[k] for k in d.files}
    Xtr, ytr, str_ = _load_split("train")
    Xte, yte, ste = _load_split("test")
    d = dict(X_train=Xtr, y_train=ytr, s_train=str_, X_test=Xte, y_test=yte, s_test=ste)
    np.savez(CACHE, **d)
    return d


def prepare(channels=None, train_fraction=1.0, seed=42):
    """Train/val/test to'plamlarini tayyorlaydi.

    channels       – ishlatiladigan kanallar indekslari (None = barcha 9 ta)
    train_fraction – train'ning qancha qismi olinadi (har sinfdan teng ulushda)
    """
    raw = load_raw()
    X, y, s = raw["X_train"], raw["y_train"], raw["s_train"]

    # 1) Kishilar bo'yicha validatsiya: bitta odam faqat bitta to'plamda bo'ladi
    is_val = np.isin(s, VAL_SUBJECTS)
    Xtr, ytr = X[~is_val], y[~is_val]
    Xva, yva = X[is_val], y[is_val]
    Xte, yte = raw["X_test"], raw["y_test"]

    # 2) Ma'lumot hajmi tajribasi: har sinfdan bir xil ulush
    if train_fraction < 1.0:
        rng = np.random.default_rng(seed)
        keep = []
        for c in np.unique(ytr):
            idx = np.flatnonzero(ytr == c)
            n = max(1, int(round(len(idx) * train_fraction)))
            keep.append(rng.choice(idx, n, replace=False))
        keep = np.sort(np.concatenate(keep))
        Xtr, ytr = Xtr[keep], ytr[keep]

    # 3) Kanal tanlash
    if channels is not None:
        Xtr, Xva, Xte = Xtr[..., channels], Xva[..., channels], Xte[..., channels]

    # 4) Normalizatsiya: o'rtacha va og'ish faqat train'dan
    mean = Xtr.mean(axis=(0, 1), keepdims=True)
    std = Xtr.std(axis=(0, 1), keepdims=True) + 1e-8
    norm = lambda a: ((a - mean) / std).astype(np.float32)

    return dict(
        X_train=norm(Xtr), y_train=ytr,
        X_val=norm(Xva), y_val=yva,
        X_test=norm(Xte), y_test=yte,
        mean=mean, std=std,
    )


class GpuLoader:
    """Butun to'plamni GPU xotirasida saqlab, batch'larga bo'lib beradi.

    Ma'lumot kichik (~30 MB), shuning uchun har batch'da CPU→GPU nusxalash
    bo'lmaydi va GPU to'liq band bo'ladi (DataLoader'dan tezroq).
    """

    def __init__(self, X, y, batch_size, shuffle, device, seed=0):
        self.X = torch.as_tensor(X, device=device)
        self.y = torch.as_tensor(y, device=device)
        self.bs, self.shuffle = batch_size, shuffle
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def __len__(self):
        return (len(self.y) + self.bs - 1) // self.bs

    def __iter__(self):
        n = len(self.y)
        idx = (torch.randperm(n, device=self.X.device, generator=self.gen)
               if self.shuffle else torch.arange(n, device=self.X.device))
        for i in range(0, n, self.bs):
            j = idx[i:i + self.bs]
            yield self.X[j], self.y[j]


def make_loaders(data, device, batch_size=64, seed=0):
    return (
        GpuLoader(data["X_train"], data["y_train"], batch_size, True, device, seed),
        GpuLoader(data["X_val"], data["y_val"], 512, False, device),
        GpuLoader(data["X_test"], data["y_test"], 512, False, device),
    )
