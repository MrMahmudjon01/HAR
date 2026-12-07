"""Bir nechta HAR datasetini bitta formatga keltirish (v3).

Har bir dataset telefondagi bilan AYNAN BIR XIL zanjirdan o'tadi (src/phone.py StreamProcessor):
50 Hz ga qayta namunalash, median + 20 Hz filtr, gravitatsiyani 0,3 Hz bilan ajratish, g va rad/s.
Har bir ishtirokchining "turish" holatidagi o'rtacha gravitatsiyasi UCI yo'nalishiga buriladi –
bu ilovadagi "Kalibrlash" tugmasi bilan bir xil amal. Natija: (N, 128, 9) UCI kanal tartibida.

Yagona sinflar (v3):
"""
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import phone as PH

ROOT = Path(__file__).resolve().parents[1]
EXTRA = ROOT / "data" / "extra"
CACHE = ROOT / "data" / "v3_cache.npz"

CLASSES_V3 = ["Yurish", "Yugurish", "Zinadan chiqish", "Zinadan tushish", "O‘tirish", "Turish", "Yotish", "Velosiped"]
WALK, RUN, UP, DOWN, SIT, STAND, LIE, BIKE = range(8)


def calib_rotation(stand_acc_ms2):
    """Turish holatidagi xom tezlanishdan (telefon o'qlarida, m/s²) → UCI yo'nalishiga burish matritsasi."""
    g = np.asarray(stand_acc_ms2, float).mean(0) / PH.G
    return PH.rotation_between(g, PH.UCI_STAND_G)


def windows_from_stream(t_ms, acc_ms2, gyro_rad, R):
    """Uzluksiz yozuv → oynalar (telefon zanjiri orqali)."""
    rows = np.column_stack([t_ms, acc_ms2, np.rad2deg(gyro_rad)])
    return PH.process_recording(rows, rotation=R, warmup_s=3.0)


# ---------------- UCI HAR (allaqachon tayyor oynalar) ----------------
def load_uci():
    raw = D.load_raw()
    m = {0: WALK, 1: UP, 2: DOWN, 3: SIT, 4: STAND, 5: LIE}
    X = np.concatenate([raw["X_train"], raw["X_test"]])
    y = np.array([m[v] for v in np.concatenate([raw["y_train"], raw["y_test"]])])
    s = np.concatenate([raw["s_train"], raw["s_test"]])
    return X, y, s


# ---------------- MotionSense (iPhone 6s, old cho'ntak, 50 Hz) ----------------
def load_motionsense():
    zf = zipfile.ZipFile(EXTRA / "motionsense" / "A_DeviceMotion_data.zip")
    m = {"wlk": WALK, "jog": RUN, "ups": UP, "dws": DOWN, "sit": SIT, "std": STAND}
    files = {}
    for n in zf.namelist():
        mm = re.match(r"A_DeviceMotion_data/(\w+)_\d+/sub_(\d+)\.csv$", n)
        if mm:
            files.setdefault(int(mm.group(2)), []).append((mm.group(1), n))

    def read(n):
        df = pd.read_csv(zf.open(n))
        # iOS: gravity + userAcceleration (g, Yerga qarab) → Android akselerometri: −(…)·G m/s²
        acc = -(df[["gravity.x", "gravity.y", "gravity.z"]].to_numpy()
                + df[["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]].to_numpy()) * PH.G
        gyr = df[["rotationRate.x", "rotationRate.y", "rotationRate.z"]].to_numpy()
        return acc, gyr

    Xs, ys, ss = [], [], []
    for sub, lst in files.items():
        stand = [read(n)[0] for a, n in lst if a == "std"]
        R = calib_rotation(np.concatenate(stand)) if stand else None
        for a, n in lst:
            if a not in m:
                continue
            acc, gyr = read(n)
            w = windows_from_stream(np.arange(len(acc)) * 20.0, acc, gyr, R)
            if len(w):
                Xs.append(w); ys.append(np.full(len(w), m[a])); ss.append(np.full(len(w), 1000 + sub))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)


# ---------------- WISDM 2019 (Android, cho'ntak, 20 Hz) ----------------
def load_wisdm():
    zf = zipfile.ZipFile(EXTRA / "wisdm" / "wisdm.zip")
    names = zf.namelist()
    inner = [n for n in names if n.endswith(".zip")]
    if inner and not any("raw/phone/accel" in n for n in names):   # ichma-ich zip bo'lsa
        zf = zipfile.ZipFile(io.BytesIO(zf.read(inner[0])))
        names = zf.namelist()
    m = {"A": WALK, "B": RUN, "D": SIT, "E": STAND}   # C (zina) yuqori/pastga ajratilmagan – olinmaydi

    def read(n):
        txt = zf.read(n).decode("utf-8", "ignore").replace(";", "")
        df = pd.read_csv(io.StringIO(txt), header=None, names=["s", "a", "t", "x", "y", "z"],
                         dtype={"a": str}, on_bad_lines="skip")
        return df.dropna()

    Xs, ys, ss = [], [], []
    for n in sorted(names):
        mm = re.search(r"raw/phone/accel/data_(\d+)_accel_phone\.txt$", n)
        if not mm:
            continue
        sub = int(mm.group(1))
        gname = n.replace("accel", "gyro")
        if gname not in names:
            continue
        acc_df, gyr_df = read(n), read(gname)
        segs = {}
        for a, g in acc_df.groupby("a"):
            gg = gyr_df[gyr_df.a == a]
            if a not in m or len(g) < 200 or len(gg) < 200:
                continue
            t = g.t.to_numpy(float) / 1e6           # ns → ms
            order = np.argsort(t)
            t, acc = t[order], g[["x", "y", "z"]].to_numpy(float)[order]
            tg = gg.t.to_numpy(float) / 1e6
            og = np.argsort(tg)
            gyr = np.column_stack([np.interp(t, tg[og], gg[c].to_numpy(float)[og]) for c in "xyz"])
            segs[a] = (t, acc, gyr)
        if "E" not in segs:
            continue
        R = calib_rotation(segs["E"][1])
        for a, (t, acc, gyr) in segs.items():
            w = windows_from_stream(t - t[0], acc, gyr, R)
            if len(w):
                Xs.append(w); ys.append(np.full(len(w), m[a])); ss.append(np.full(len(w), 2000 + sub))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)


# ---------------- HHAR (8 xil telefon, bel, 50–200 Hz) ----------------
def load_hhar():
    zf = zipfile.ZipFile(EXTRA / "hhar" / "hhar.zip")
    names = zf.namelist()
    inner = [n for n in names if n.endswith(".zip") and "Activity" in n]
    if inner:
        zf = zipfile.ZipFile(io.BytesIO(zf.read(inner[0])))
        names = zf.namelist()
    pick = lambda key: next(n for n in names if n.endswith(f"Phones_{key}.csv"))
    cols = ["Creation_Time", "x", "y", "z", "User", "Device", "gt"]
    dt = {"x": "float32", "y": "float32", "z": "float32", "User": "category", "Device": "category", "gt": "category"}
    acc = pd.read_csv(zf.open(pick("accelerometer")), usecols=cols, dtype=dt)
    gyr = pd.read_csv(zf.open(pick("gyroscope")), usecols=cols, dtype=dt)
    m = {"walk": WALK, "stairsup": UP, "stairsdown": DOWN, "sit": SIT, "stand": STAND, "bike": BIKE}
    users = {u: i for i, u in enumerate(sorted(acc.User.dropna().unique()))}

    Xs, ys, ss = [], [], []
    for (u, dev), a in acc.groupby(["User", "Device"], observed=True):
        g = gyr[(gyr.User == u) & (gyr.Device == dev)]
        if len(a) < 1000 or len(g) < 1000:
            continue
        a = a.sort_values("Creation_Time")
        g = g.sort_values("Creation_Time")
        st = a[a["gt"] == "stand"]
        if len(st) < 200:
            continue
        R = calib_rotation(st[["x", "y", "z"]].to_numpy(float))
        # bir xil faoliyatning uzluksiz bo'laklari (gt o'zgarganda yangi bo'lak)
        lab = a["gt"].astype(str).to_numpy()
        cut = np.flatnonzero(lab[1:] != lab[:-1]) + 1
        for i0, i1 in zip(np.r_[0, cut], np.r_[cut, len(a)]):
            act = lab[i0]
            if act not in m or i1 - i0 < 500:
                continue
            seg = a.iloc[i0:i1]
            t = seg.Creation_Time.to_numpy(float) / 1e6       # ns → ms
            tg = g.Creation_Time.to_numpy(float) / 1e6
            sel = (tg >= t[0] - 100) & (tg <= t[-1] + 100)
            if sel.sum() < 100:
                continue
            gy = np.column_stack([np.interp(t, tg[sel], g[c].to_numpy(float)[sel]) for c in "xyz"])
            w = windows_from_stream(t - t[0], seg[["x", "y", "z"]].to_numpy(float), gy, R)
            if len(w):
                Xs.append(w); ys.append(np.full(len(w), m[act])); ss.append(np.full(len(w), 3000 + users[u]))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)


LOADERS = {"uci": load_uci, "motionsense": load_motionsense, "wisdm": load_wisdm, "hhar": load_hhar}


def build_all(which=None, log=print):
    """Hamma datasetlarni yuklab, bitta keshga yozadi. Qaytaradi: dict(X, y, s, ds)."""
    parts = {}
    if CACHE.exists():
        c = np.load(CACHE, allow_pickle=False)
        for name in np.unique(c["ds"]):
            k = c["ds"] == name
            parts[str(name)] = (c["X"][k], c["y"][k], c["s"][k])
    for name, fn in LOADERS.items():
        if which and name not in which:
            continue
        if name in parts:
            continue
        try:
            X, y, s = fn()
        except (FileNotFoundError, StopIteration, KeyError, zipfile.BadZipFile, EOFError) as e:
            log(f"  {name}: o'tkazildi ({type(e).__name__}: {e})")
            continue
        parts[name] = (X.astype(np.float32), y.astype(np.int64), s.astype(np.int64))
        log(f"  {name}: {len(y)} oyna, {len(np.unique(s))} kishi, sinflar: "
            + ", ".join(f"{CLASSES_V3[c]} {n}" for c, n in zip(*np.unique(y, return_counts=True))))
        X_all = np.concatenate([p[0] for p in parts.values()])
        np.savez(CACHE, X=X_all, y=np.concatenate([p[1] for p in parts.values()]),
                 s=np.concatenate([p[2] for p in parts.values()]),
                 ds=np.concatenate([np.full(len(p[1]), k) for k, p in parts.items()]))
    ds = np.concatenate([np.full(len(p[1]), k) for k, p in parts.items()])
    return dict(X=np.concatenate([p[0] for p in parts.values()]), y=np.concatenate([p[1] for p in parts.values()]),
                s=np.concatenate([p[2] for p in parts.values()]), ds=ds)
