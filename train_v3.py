"""v3: bir nechta datasetda (UCI + MotionSense + WISDM [+ HHAR]) ko'p sinfli model o'qitish.

    python train_v3.py                 # CNN-wide va CNN, har biri 3 seed
    python train_v3.py --models CNN-wide --seeds 42

Bo'linish ishtirokchi bo'yicha (bir odam faqat bitta qismda):
  * UCI – asl train/test bo'linishi saqlanadi (natijani avvalgisi bilan solishtirish uchun);
  * qolgan datasetlar – har birida ishtirokchilarning 20% test, 10% validatsiya.
Normallashtirish faqat train bo'yicha. O'qitishda tasodifiy burilish augmentation, harorat himoyasi.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score

from src import data as D
from src import hw
from src import evaluate as E
from src.augment import Augmenter, rotate_normalized
from src.datasets_extra import CLASSES_V3, build_all
from src.models import CNN1D, count_params
from src.train import set_seed, train_model

ROOT = Path(__file__).resolve().parent
RES, CKPT = ROOT / "results", ROOT / "checkpoints"
LOG = RES / "v3_log.txt"
CSV = RES / "v3_runs.csv"
ARCH = {"CNN-wide": 128, "CNN": 64}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def split(d, seed=0):
    rng = np.random.default_rng(seed)
    part = np.empty(len(d["y"]), dtype="<U5")
    raw = D.load_raw()
    uci_test = set(np.unique(raw["s_test"]))
    for ds in np.unique(d["ds"]):
        k = d["ds"] == ds
        subs = np.unique(d["s"][k])
        if ds == "uci":
            test = uci_test
            val = set(D.VAL_SUBJECTS)
        else:
            perm = rng.permutation(subs)
            n_te, n_va = max(1, round(0.2 * len(subs))), max(1, round(0.1 * len(subs)))
            test, val = set(perm[:n_te]), set(perm[n_te:n_te + n_va])
        for i in np.flatnonzero(k):
            s = d["s"][i]
            part[i] = "test" if s in test else "val" if s in val else "train"
    return part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["CNN-wide", "CNN"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 2024])
    ap.add_argument("--hot", type=float, default=0, help=">0 bo'lsa CPU harorat himoyasi")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True); CKPT.mkdir(exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = build_all(log=log)
    present = sorted(np.unique(d["y"]).tolist())             # faqat mavjud sinflar
    remap = {c: i for i, c in enumerate(present)}
    classes = [CLASSES_V3[c] for c in present]
    y = np.array([remap[v] for v in d["y"]])
    part = split(d)
    mean = d["X"][part == "train"].mean((0, 1)).astype(np.float32)
    std = d["X"][part == "train"].std((0, 1)).astype(np.float32) + 1e-8
    norm = lambda X: ((X - mean) / std).astype(np.float32)
    data = {f"X_{p}": norm(d["X"][part == p]) for p in ("train", "val", "test")}
    data.update({f"y_{p}": y[part == p] for p in ("train", "val", "test")})
    ds_test = d["ds"][part == "test"]
    log(f"v3 sinflar ({len(classes)}): {', '.join(classes)}")
    for p in ("train", "val", "test"):
        cnt = np.bincount(data[f"y_{p}"], minlength=len(classes))
        log(f"  {p:5s}: {len(data[f'y_{p}']):6d} oyna | " + ", ".join(f"{c} {n}" for c, n in zip(classes, cnt)))

    json.dump(dict(mean=mean.tolist(), std=std.tolist(), classes=classes, class_ids=present,
                   signals=D.SIGNALS, note="v3: UCI+MotionSense+WISDM(+HHAR), telefon zanjiri orqali"),
              open(CKPT / "v3_norm_stats.json", "w"), ensure_ascii=False, indent=1)

    cnt = np.bincount(data["y_train"], minlength=len(classes)).astype(np.float32)
    cw = torch.tensor((cnt.sum() / (len(cnt) * cnt)) ** 0.5, device=device)   # yumshoq sinf og'irligi
    guard = hw.thermal_guard(hot=a.hot, cool=a.hot - 8, log=log) if a.hot > 0 else None

    rows = pd.read_csv(CSV).to_dict("records") if CSV.exists() else []
    done = {r["key"] for r in rows}
    for name in a.models:
        for seed in a.seeds:
            key = f"v3__{name}__s{seed}"
            if key in done and (CKPT / f"{key}.pt").exists():
                continue
            set_seed(seed)
            tr, va, _ = D.make_loaders(data, device, batch_size=256, seed=seed)
            model = CNN1D(9, len(classes), width=ARCH[name])
            aug = Augmenter(mean, std, device, rot_deg=30)
            log(f"--- {key}: {count_params(model)} parametr | {hw.short_line()}")
            _, info = train_model(model, tr, va, device, CKPT / f"{key}.pt", tag=key, log=lambda m: None,
                                  augment=aug, weight_decay=1e-4, label_smoothing=0.1, select="acc",
                                  max_epochs=80, patience=12, on_epoch_end=guard, class_weight=cw)
            p = E.predict(model, data["X_test"], device)
            r = dict(key=key, model=name, seed=seed, params=count_params(model), epochs=info["epochs"],
                     train_time=round(info["total_time"]), test_acc=float((p == data["y_test"]).mean()),
                     test_f1=float(f1_score(data["y_test"], p, average="macro")))
            for ds in np.unique(ds_test):
                k = ds_test == ds
                r[f"acc_{ds}"] = float((p[k] == data["y_test"][k]).mean())
            Xr = rotate_normalized(data["X_test"], mean, std, 30, seed=123, device=str(device))
            r["test_rot30"] = float((E.predict(model, Xr, device) == data["y_test"]).mean())
            cm = confusion_matrix(data["y_test"], p, labels=range(len(classes)))
            np.save(RES / f"{key}_cm.npy", cm)
            log(f"{key}: test {r['test_acc']:.4f} | F1 {r['test_f1']:.4f} | 30° {r['test_rot30']:.4f} | "
                + " | ".join(f"{k[4:]} {v:.3f}" for k, v in r.items() if k.startswith("acc_"))
                + f" | {r['epochs']} epoxa, {r['train_time']} s")
            rows.append(r)
            pd.DataFrame(rows).to_csv(CSV, index=False)

    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c.startswith(("test_", "acc_"))]
    log("\nNATIJA (o'rtacha ± og'ish, %):\n" + df.groupby("model")[num].agg(
        lambda v: f"{100 * v.mean():.2f} ± {100 * v.std():.2f}").T.to_string())


if __name__ == "__main__":
    main()
