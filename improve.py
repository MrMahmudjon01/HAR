"""v2: modelni yaxshilash tajribalari (asosiy taqqoslashga tegmaydi).

    python improve.py            # barcha variantlar, 3 seed
    python improve.py --final    # tanlangan variantni barcha modellarga qo'llash va testda baholash

Tanlash faqat validatsiya bo'yicha (oddiy + burilgan val o'rtachasi). Test oxirida bir marta ko'riladi.
Har bir model qo'shimcha ravishda "telefon og'gan" testda baholanadi: har bir oyna 15°, 30°, 45° ga
tasodifiy o'q atrofida buriladi (telefon belda boshqacha burchakda turishini taqlid qiladi).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import data as D
from src import evaluate as E
from src import models as M
from src.augment import Augmenter, rotate_normalized
from src.train import set_seed, train_model

ROOT = Path(__file__).resolve().parent
RES, CKPT = ROOT / "results", ROOT / "checkpoints"
CSV = RES / "v2_runs.csv"
LOG = RES / "v2_log.txt"
SEEDS = [42, 7, 2024]
ANGLES = [15, 30, 45]

RECIPE = dict(weight_decay=1e-4, label_smoothing=0.1, patience=15, max_epochs=100, select="acc")
CONFIGS = {
    # nom: (model, o'qitish sozlamalari, augmentation sozlamalari yoki None)
    "A_asosiy":         ("CNN", {}, None),
    "B_retsept":        ("CNN", RECIPE, None),
    "C_aug_burilish15": ("CNN", RECIPE, dict(rot_deg=15)),
    "D_aug_burilish30": ("CNN", RECIPE, dict(rot_deg=30)),
    "E_aug_burilish45": ("CNN", RECIPE, dict(rot_deg=45)),
    "F_keng_aug30":     ("CNN-wide", RECIPE, dict(rot_deg=30)),
}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def acc_of(model, X, y, device):
    return float((E.predict(model, X, device) == y).mean())


def evaluate_all(model, d, device, prefix):
    """val/test: oddiy va burilgan holatda aniqlik."""
    out = {}
    for split in ("val", "test"):
        X, y = d[f"X_{split}"], d[f"y_{split}"]
        p = E.predict(model, X, device)
        out[f"{split}_acc"] = float((p == y).mean())
        if split == "test":
            out["test_f1"] = float(E.metrics(y, p)["macro_f1"])
        for a in ANGLES:
            Xr = rotate_normalized(X, d["mean"], d["std"], a, seed=123, device=str(device))
            out[f"{split}_rot{a}"] = acc_of(model, Xr, y, device)
    return out


def run(cfg, model_name, recipe, aug, seed, device, d):
    key = f"v2__{cfg}__{model_name}__s{seed}"
    done = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame()
    if len(done) and key in set(done["key"]) and (CKPT / f"{key}.pt").exists():
        return
    set_seed(seed)
    tr, va, _ = D.make_loaders(d, device, batch_size=64, seed=seed)
    model = M.build(model_name)
    augment = Augmenter(d["mean"], d["std"], device, **aug) if aug else None
    rec = dict(recipe)
    hist, info = train_model(model, tr, va, device, CKPT / f"{key}.pt", tag=f"{cfg}/{model_name}/s{seed}",
                             log=lambda m: None, augment=augment,
                             max_epochs=rec.pop("max_epochs", 50), patience=rec.pop("patience", 8), **rec)
    r = dict(key=key, config=cfg, model=model_name, seed=seed, params=M.count_params(model),
             epochs=info["epochs"], best_epoch=info["best_epoch"], train_time=info["total_time"],
             **evaluate_all(model, d, device, key))
    log(f"{key}: val {r['val_acc']:.4f} | val@30° {r['val_rot30']:.4f} | epoxa {r['epochs']} ({r['train_time']:.0f}s)")
    pd.concat([done, pd.DataFrame([r])], ignore_index=True).to_csv(CSV, index=False)


def table(df, cols):
    g = df.groupby(["config", "model"], sort=False)
    out = pd.DataFrame({"params": g.params.first()})
    for c in cols:
        out[c] = g[c].agg(lambda v: f"{100 * v.mean():.2f} ± {100 * v.std():.2f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--config", default=None, help="--final uchun tanlangan variant")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    d = D.prepare()
    RES.mkdir(exist_ok=True)

    if not a.final:
        for cfg, (mn, rec, aug) in CONFIGS.items():
            for s in SEEDS:
                run(cfg, mn, rec, aug, s, device, d)
        df = pd.read_csv(CSV)
        df = df[df.config.isin(CONFIGS)]
        df["val_score"] = (df.val_acc + df[[f"val_rot{x}" for x in ANGLES]].mean(1)) / 2
        log("\nVALIDATSIYA (tanlash shu bo'yicha):\n" +
            table(df, ["val_acc", "val_rot15", "val_rot30", "val_rot45", "val_score"]).to_string())
        best = df.groupby("config").val_score.mean().idxmax()
        log(f"Validatsiya bo'yicha eng yaxshi variant: {best}")
        json.dump(dict(best=best), open(RES / "v2_best.json", "w"))
        return

    best = a.config or json.load(open(RES / "v2_best.json"))["best"]
    mn, rec, aug = CONFIGS[best]
    log(f"--- FINAL: '{best}' retsepti uchala arxitekturaga ---")
    for model_name in ["CNN", "LSTM", "CNN-LSTM"] + (["CNN-wide"] if mn == "CNN-wide" else []):
        for s in SEEDS:
            run(f"final_{best}", model_name, rec, aug, s, device, d)
    df = pd.read_csv(CSV)
    sel = df[df.config.isin(["A_asosiy", f"final_{best}"]) | ((df.config == best))]
    log("\nTEST (bir marta):\n" + table(sel, ["test_acc", "test_rot15", "test_rot30", "test_rot45"]).to_string())


if __name__ == "__main__":
    main()
