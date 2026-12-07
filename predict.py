"""Saqlangan modellarni ishlatish va tekshirish.

    python predict.py --uci-test                # norm_stats.json to'g'riligini tekshirish (UCI test)
    python predict.py --selftest                # telefon zanjirini telefonsiz sinash
    python predict.py recordings/*.csv          # telefonda yozib olingan fayllarni baholash
    python predict.py recordings/*.csv --model CNN

Yozuv fayli nomida sinf raqami bo'lsa (masalan 20261208_101500_0_Yurish.csv),
aniqlik va xatoliklar matritsasi ham chiqariladi.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src import data as D
from src import phone as PH
from src.deploy import MAIN, SEEDS, Predictor, save_norm_stats

ROOT = Path(__file__).resolve().parent
CALIB = ROOT / "recordings" / "calibration.json"
SHORT = ["Yurish", "Zina↑", "Zina↓", "O‘tirish", "Turish", "Yotish"]


def print_cm(y, p):
    cm = confusion_matrix(y, p, labels=range(6))
    print(pd.DataFrame(cm, index=[f"haqiqiy {s}" for s in SHORT], columns=SHORT).to_string())


def uci_test():
    """Normalizatsiya fayli bilan xom UCI testni baholab, o'qitishdagi natija bilan solishtirish."""
    path = save_norm_stats()
    print("Saqlandi:", path)
    raw = D.load_raw()
    X, y = raw["X_test"], raw["y_test"]
    runs = pd.read_csv(ROOT / "results" / "runs.csv").set_index("key")
    print(f"{'checkpoint':38s} {'hozir':>8s} {'o‘qitishda':>11s}")
    worst = 0.0
    for name in MAIN:
        P = Predictor(name)
        x = torch.as_tensor((X - P.mean) / P.std, device=P.device)
        for seed, m in zip(SEEDS, P.models):
            with torch.no_grad():
                acc = (m(x).argmax(1).cpu().numpy() == y).mean()
            key = f"main__{name}__ch9__f1.0__s{seed}"
            ref = runs.loc[key, "accuracy"]
            worst = max(worst, abs(acc - ref))
            print(f"{key:38s} {acc:8.4f} {ref:11.4f}")
        print(f"  {name} ansambl (3 seed): {(P.predict_proba(X).argmax(1) == y).mean():.4f}")
    P = Predictor("all")
    print(f"Hammasi ansambl (9 checkpoint): {(P.predict_proba(X).argmax(1) == y).mean():.4f}")
    print("✓ Mos keldi" if worst < 1e-6 else f"✗ Farq bor: {worst}")


def uci_segments():
    """UCI test oynalaridan uzluksiz signallarni tiklash (50% ustma-ust oynalar)."""
    raw = D.load_raw()
    X, y, s = raw["X_test"], raw["y_test"], raw["s_test"]
    segs, cur = [], None
    for i in range(len(X)):
        cont = (cur is not None and y[i] == y[i - 1] and s[i] == s[i - 1]
                and np.allclose(X[i - 1, 64:], X[i, :64], atol=1e-6))
        if cont:
            cur["x"].append(X[i, 64:])
        else:
            if cur:
                segs.append(cur)
            cur = dict(x=[X[i]], y=int(y[i]), s=int(s[i]))
    segs.append(cur)
    return [dict(x=np.concatenate(c["x"]), y=c["y"], s=c["s"]) for c in segs]


def to_phone_units(sig, rng):
    """UCI signal (T, 9) → telefon brauzeri beradigan ko'rinish: ~60 Hz notekis,
    m/s² (gravitatsiya bilan), °/s, telefon o'qlarida."""
    total = sig[:, 6:9] * PH.G                  # g → m/s²
    gyro = np.rad2deg(sig[:, 3:6])              # rad/s → °/s
    Rt = PH.REMAP.T                             # UCI o'qlari → telefon o'qlari
    v = np.hstack([total @ Rt.T, gyro @ Rt.T])
    t50 = np.arange(len(sig)) * PH.DT_MS
    dt = rng.normal(1000 / 60, 2.0, size=int(len(sig) * 1.3) + 10).clip(8, 30)
    t60 = np.cumsum(dt)
    t60 = t60[t60 <= t50[-1]]
    out = np.column_stack([t60] + [np.interp(t60, t50, v[:, k]) for k in range(6)])
    out[:, 1:] += rng.normal(0, 0.02, out[:, 1:].shape)  # sensor shovqini
    return out + np.r_[1000.0, np.zeros(6)]


def selftest(model):
    rng = np.random.default_rng(0)
    segs = uci_segments()
    P = Predictor(model)
    ys, ps = [], []
    for sg in segs:
        rows = to_phone_units(sg["x"], rng)
        wins = PH.process_recording(rows, rotation=None, warmup_s=3.0)
        if len(wins) == 0:
            continue
        ps.append(P.predict_proba(wins).argmax(1))
        ys.append(np.full(len(wins), sg["y"]))
    y, p = np.concatenate(ys), np.concatenate(ps)
    print(f"Uzluksiz segmentlar: {len(segs)}, telefon zanjiridan chiqqan oynalar: {len(y)}")
    print(f"Model: {model} | aniqlik {accuracy_score(y, p):.4f} | macro F1 {f1_score(y, p, average='macro'):.4f}")
    print_cm(y, p)


def eval_files(files, model):
    rot = None
    if CALIB.exists():
        rot = np.array(json.loads(CALIB.read_text())["rotation"])
        print("Kalibrlash:", CALIB)
    else:
        print("Kalibrlash fayli yo‘q: standart yo‘nalish ishlatiladi")
    P = Predictor(model)
    ys, ps = [], []
    for f in files:
        rows = pd.read_csv(f).to_numpy(float)
        wins = PH.process_recording(rows, rotation=rot)
        if len(wins) == 0:
            print(f"{Path(f).name}: juda qisqa (kamida ~6 s kerak)")
            continue
        pred = P.predict_proba(wins).argmax(1)
        cnt = np.bincount(pred, minlength=6)
        dist = ", ".join(f"{SHORT[k]} {c}" for k, c in enumerate(cnt) if c)
        m = re.search(r"_(\d)_", Path(f).name)
        line = f"{Path(f).name}: {len(wins)} oyna → {dist}"
        if m:
            lab = int(m.group(1))
            line += f" | to‘g‘ri: {(pred == lab).mean() * 100:.1f}%"
            ys.append(np.full(len(pred), lab))
            ps.append(pred)
        print(line)
    if ys:
        y, p = np.concatenate(ys), np.concatenate(ps)
        print(f"\nJAMI: {len(y)} oyna | aniqlik {accuracy_score(y, p):.4f} | "
              f"macro F1 {f1_score(y, p, average='macro', labels=sorted(set(y))):.4f}")
        print_cm(y, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--model", default="all", choices=["all"] + MAIN)
    ap.add_argument("--uci-test", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.uci_test:
        uci_test()
    if a.selftest:
        selftest(a.model)
    if a.files:
        eval_files(a.files, a.model)
    if not (a.uci_test or a.selftest or a.files):
        ap.print_help()


if __name__ == "__main__":
    main()
