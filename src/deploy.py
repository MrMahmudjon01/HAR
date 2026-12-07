"""Tayyor modelni ishlatish: normalizatsiya qiymatlari va bashorat qiluvchi (Predictor).

Normalizatsiya qiymatlari checkpoints/norm_stats.json da saqlanadi.
Ular o'qitishdagi bilan aynan bir xil: faqat train kishilaridan hisoblangan.
"""
import json
from pathlib import Path

import numpy as np
import torch

from . import data as D
from . import models as M

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints"
NORM_PATH = CKPT / "norm_stats.json"
SEEDS = [42, 7, 2024]
MAIN = ["CNN", "LSTM", "CNN-LSTM"]


def save_norm_stats():
    d = D.prepare()  # o'qitishdagi bilan bir xil (9 kanal, 100% train)
    stats = dict(
        channels=D.SIGNALS,
        mean=d["mean"].reshape(-1).tolist(),
        std=d["std"].reshape(-1).tolist(),
        classes=D.CLASSES,
        window=128, fs=50,
        note="O'rtacha va og'ish faqat train kishilaridan (val: 7, 17, 23, 28 kirmaydi)",
    )
    CKPT.mkdir(exist_ok=True)
    NORM_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return NORM_PATH


def load_norm_stats():
    if not NORM_PATH.exists():
        save_norm_stats()
    s = json.loads(NORM_PATH.read_text(encoding="utf-8"))
    return np.array(s["mean"], np.float32), np.array(s["std"], np.float32)


class Predictor:
    """Xom (UCI birliklaridagi) oynalar (N, 128, 9) uchun sinf ehtimolliklari.

    model: "CNN", "LSTM", "CNN-LSTM" – 3 ta seed o'rtachasi;
           "all" – 3 model × 3 seed = 9 ta checkpoint o'rtachasi (ansambl).
    """

    def __init__(self, model="all", device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.mean, self.std = load_norm_stats()
        names = MAIN if model == "all" else [model]
        self.models = []
        for n in names:
            for s in SEEDS:
                p = CKPT / f"main__{n}__ch9__f1.0__s{s}.pt"
                m = M.build(n)
                m.load_state_dict(torch.load(p, map_location="cpu"))
                self.models.append(m.to(self.device).eval())
        self.name = model

    @torch.no_grad()
    def predict_proba(self, windows):
        x = (np.asarray(windows, np.float32) - self.mean) / self.std
        x = torch.as_tensor(x, device=self.device)
        p = sum(torch.softmax(m(x), 1) for m in self.models) / len(self.models)
        return p.cpu().numpy()
