"""v3 modelini telefonga eksport qilish (ilovaning o'zida ishlashi uchun).

    python export_mobile.py            # validatsiya bo'yicha eng yaxshi v3 checkpoint
    python export_mobile.py --key v3__CNN__s42

Natija:
  android/res/raw/har_model.bin  – og'irliklar (BatchNorm konvolyutsiyaga qo'shilgan), normallashtirish,
                                   filtr koeffitsientlari; little-endian float32
  android/test/stream.csv, android/test/expected.csv – Java kodini Python bilan solishtirish uchun etalon

Fayl tuzilishi (hammasi little-endian):
  int32 magic 'HAR3', version=1, K (sinflar), width
  int32 class_ids[K]                     – CLASSES_V3 dagi indekslar
  float mean[9], std[9]
  double sos_noise[2*6], zi_noise[2*2], sos_grav[2*6], zi_grav[2*2], uci_stand_g[3]   (butter(3) = 2 bo‘lim)
  float conv1 W[w][9][5], b[w];  conv2 W[w][w][5], b[w];  conv3 W[2w][w][3], b[2w];  fc W[K][2w], b[K]
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import signal

from src import data as D
from src import phone as PH
from src.datasets_extra import CLASSES_V3, build_all
from src.models import CNN1D

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoints"
OUT = ROOT / "android" / "res" / "raw" / "har_model.bin"
TEST = ROOT / "android" / "test"
WIDTH = {"CNN-wide": 128, "CNN": 64}


def fold(conv, bn):
    s = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
    W = conv.weight.detach() * s[:, None, None]
    b = (conv.bias.detach() - bn.running_mean) * s + bn.bias.detach()
    return W.numpy().astype(np.float32), b.numpy().astype(np.float32)


def load(key, K):
    name = key.split("__")[1]
    m = CNN1D(9, K, width=WIDTH[name])
    m.load_state_dict(torch.load(CKPT / f"{key}.pt", map_location="cpu"))
    return m.eval()


def val_data(stats):
    import train_v3 as T
    d = build_all(log=lambda *_: None)
    ids = stats["class_ids"]
    remap = {c: i for i, c in enumerate(ids)}
    part = T.split(d)
    k = part == "val"
    mean, std = np.array(stats["mean"], np.float32), np.array(stats["std"], np.float32)
    return ((d["X"][k] - mean) / std).astype(np.float32), np.array([remap[v] for v in d["y"][k]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=None)
    a = ap.parse_args()
    stats = json.load(open(CKPT / "v3_norm_stats.json"))
    K = len(stats["class_ids"])

    if a.key:
        key = a.key
    else:
        Xv, yv = val_data(stats)
        runs = pd.read_csv(ROOT / "results" / "v3_runs.csv")
        scores = {}
        with torch.no_grad():
            for key in runs.key:
                m = load(key, K)
                p = torch.cat([m(torch.from_numpy(Xv[i:i + 2048])).argmax(1) for i in range(0, len(Xv), 2048)])
                scores[key] = float((p.numpy() == yv).mean())
        for k_, v in sorted(scores.items(), key=lambda x: -x[1]):
            print(f"  {k_:22s} val {v:.4f}")
        key = max(scores, key=scores.get)
    print("Tanlangan:", key)
    m = load(key, K)
    f = m.features
    layers = [fold(f[0][0], f[0][1]), fold(f[1][0], f[1][1]), fold(f[3][0], f[3][1])]
    fc = m.head[2]
    w = WIDTH[key.split("__")[1]]

    sos_n = signal.butter(3, 20, fs=PH.FS, output="sos")
    sos_g = signal.butter(3, 0.3, fs=PH.FS, output="sos")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "wb") as fo:
        fo.write(struct.pack("<4i", 0x48415233, 1, K, w))
        fo.write(struct.pack(f"<{K}i", *stats["class_ids"]))
        for arr in [stats["mean"], stats["std"]]:
            fo.write(np.asarray(arr, "<f4").tobytes())
        for arr in [sos_n.ravel(), signal.sosfilt_zi(sos_n).ravel(),       # filtrlar float64: IIR aniqligi uchun
                    sos_g.ravel(), signal.sosfilt_zi(sos_g).ravel(), PH.UCI_STAND_G]:
            fo.write(np.asarray(arr, "<f8").tobytes())
        for W, b in layers + [(fc.weight.detach().numpy(), fc.bias.detach().numpy())]:
            fo.write(np.asarray(W, "<f4").tobytes())
            fo.write(np.asarray(b, "<f4").tobytes())
    print(f"Yozildi: {OUT} ({OUT.stat().st_size / 1024:.0f} KB), sinflar: "
          + ", ".join(CLASSES_V3[c] for c in stats["class_ids"]))

    # --- Etalon: MotionSense yozuvi (yurish + yugurish) → Python zanjiri + model ehtimolliklari ---
    import zipfile
    zf = zipfile.ZipFile(ROOT / "data/extra/motionsense/A_DeviceMotion_data.zip")
    rows, t = [], 0.0
    for n in ["A_DeviceMotion_data/std_6/sub_3.csv", "A_DeviceMotion_data/wlk_7/sub_3.csv",
              "A_DeviceMotion_data/jog_9/sub_3.csv"]:
        df = pd.read_csv(zf.open(n)).iloc[:1500]
        acc = -(df[["gravity.x", "gravity.y", "gravity.z"]].to_numpy()
                + df[["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]].to_numpy()) * PH.G
        gyr = np.rad2deg(df[["rotationRate.x", "rotationRate.y", "rotationRate.z"]].to_numpy())
        # telefon kabi notekis vaqt (±3 ms) – qayta namunalash ham tekshiriladi
        dt = 20.0 + np.random.default_rng(len(rows)).uniform(-3, 3, len(df))
        tt = t + np.cumsum(dt)
        t = tt[-1]
        rows.append(np.column_stack([tt, acc, gyr]))
    rows = np.vstack(rows)
    R, g = PH.calibration_from_standing(rows[:400, 1:4])
    wins = PH.process_recording(rows, rotation=R, warmup_s=0)
    mean, std = np.array(stats["mean"], np.float32), np.array(stats["std"], np.float32)
    with torch.no_grad():
        probs = torch.softmax(m(torch.from_numpy((wins - mean) / std)), 1).numpy()
    TEST.mkdir(parents=True, exist_ok=True)
    np.savetxt(TEST / "stream.csv", rows, delimiter=",", fmt="%.6f")
    np.savetxt(TEST / "calib.csv", R, delimiter=",", fmt="%.10f")
    np.savetxt(TEST / "expected.csv", np.column_stack([wins[:, -1, :], probs]), delimiter=",", fmt="%.7f")
    print(f"Etalon: {len(rows)} namuna → {len(wins)} oyna, bashorat: "
          + " ".join(CLASSES_V3[stats['class_ids'][c]][:4] for c in probs.argmax(1)[::6]))


if __name__ == "__main__":
    main()
