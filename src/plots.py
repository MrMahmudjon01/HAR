"""Grafiklar: results/figures/ ga PNG sifatida saqlanadi."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import data as D

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"

# Referat bilan bir xil ranglar
COLORS = {"CNN": "#2F7D5B",       # choy-yashil
          "LSTM": "#C2603A",      # terrakota
          "CNN-LSTM": "#9DB08A",  # adaçayı
          "GRU": "#5B6C8F"}
MAIN = ["CNN", "LSTM", "CNN-LSTM"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 11,
})


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print("  grafik:", FIG / name)


# ---------- 1–2: ma'lumot ----------
def class_distribution():
    raw = D.load_raw()
    y = np.concatenate([raw["y_train"], raw["y_test"]])
    cnt = np.bincount(y, minlength=6)
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(D.CLASSES, cnt, color="#2F7D5B")
    ax.bar_label(bars, padding=2)
    ax.set_title("1. Sinflar taqsimoti (UCI HAR, train + test)")
    ax.set_ylabel("Namunalar soni")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _save(fig, "01_sinflar_taqsimoti.png")


def signal_examples():
    raw = D.load_raw()
    X, y = raw["X_train"], raw["y_train"]
    t = np.arange(128) / 50
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.5), sharex=True, sharey=True)
    for c, ax in enumerate(axes.flat):
        i = np.flatnonzero(y == c)[10]
        ax.plot(t, X[i, :, 0], color="#2F7D5B", lw=1.2)
        ax.set_title(D.CLASSES[c])
    for ax in axes[1]:
        ax.set_xlabel("Vaqt, s")
    for ax in axes[:, 0]:
        ax.set_ylabel("body_acc_x, g")
    fig.suptitle("2. Har bir harakat uchun signal namunasi (2,56 s)")
    _save(fig, "02_signal_namunalari.png")


# ---------- 3–6: natijalar ----------
def _runs():
    return pd.read_csv(RES / "runs.csv")


def learning_curves():
    runs = _runs()
    runs = runs[runs.experiment == "main"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in MAIN:
        for k, key in enumerate(runs[runs.model == name].key):
            h = json.load(open(RES / "histories" / f"{key}.json"))
            ax.plot(range(1, len(h["val_acc"]) + 1), np.array(h["val_acc"]) * 100,
                    color=COLORS[name], lw=2 if k == 0 else 0.9, alpha=1 if k == 0 else 0.45,
                    label=name if k == 0 else None)
    ax.set_xlabel("Epoxa")
    ax.set_ylabel("Validatsiya aniqligi, %")
    ax.set_title("3. O‘rganish egri chiziqlari (qalin – seed 42, ingichka – boshqa seed’lar)")
    ax.legend()
    _save(fig, "03_organish_egri_chiziqlari.png")


def confusion_matrices():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    short = ["Yurish", "Zina ↑", "Zina ↓", "O‘tirish", "Turish", "Yotish"]
    for ax, name in zip(axes, MAIN):
        cm = np.load(RES / "cm" / f"main__{name}__ch9__f1.0__s42.npy")
        pct = cm / cm.sum(1, keepdims=True) * 100
        sns.heatmap(pct, annot=True, fmt=".0f", cmap="Greens", cbar=False, ax=ax,
                    xticklabels=short, yticklabels=short, vmin=0, vmax=100)
        ax.set_title(f"{name} (seed 42), %")
        ax.set_xlabel("Bashorat")
        ax.set_ylabel("Haqiqiy")
    fig.suptitle("4. Xatoliklar matritsalari (satr bo‘yicha foiz)")
    _save(fig, "04_xatoliklar_matritsasi.png")


def accuracy_time_bars():
    runs = _runs()
    g = runs[runs.experiment == "main"].groupby("model").agg(
        acc=("accuracy", "mean"), acc_sd=("accuracy", "std"),
        t=("total_time", "mean"), t_sd=("total_time", "std"),
        ep=("epoch_time", "mean")).reindex(MAIN)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    c = [COLORS[m] for m in MAIN]
    b = a1.bar(MAIN, g.acc * 100, yerr=g.acc_sd * 100, color=c, capsize=5)
    a1.bar_label(b, labels=[f"{v:.2f}" for v in g.acc * 100], padding=3)
    a1.set_ylim(max(0, g.acc.min() * 100 - 8), 100)
    a1.set_title("Test aniqligi, % (o‘rtacha ± og‘ish)")
    b = a2.bar(MAIN, g.ep, color=c)
    a2.bar_label(b, labels=[f"{v:.2f} s" for v in g.ep], padding=3)
    a2.set_title("Bitta epoxa vaqti, s (RTX 2050)")
    fig.suptitle("5. Aniqlik va o‘qitish vaqti")
    _save(fig, "05_aniqlik_va_vaqt.png")


def accuracy_vs_inference():
    runs = _runs()
    inf = pd.read_csv(RES / "inference.csv").set_index("model")
    g = runs[runs.experiment == "main"].groupby("model").accuracy.mean()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in MAIN:
        x, yv = inf.loc[name, "infer_cpu_ms"], g[name] * 100
        ax.scatter(x, yv, s=220, color=COLORS[name], edgecolor="k", zorder=3)
        ax.annotate(name, (x, yv), xytext=(8, 6), textcoords="offset points", fontsize=12)
    ax.set_xlabel("1 namuna inferens vaqti CPU’da, ms (kam = yaxshi)")
    ax.set_ylabel("Test aniqligi, %")
    ax.set_title("6. Aniqlik va tezlik (chap-yuqori = eng yaxshi)")
    ax.margins(0.25)
    _save(fig, "06_aniqlik_va_inferens.png")


# ---------- qo'shimcha tajribalar ----------
def gru_vs_lstm():
    runs = _runs()
    sel = pd.concat([runs[(runs.experiment == "main") & (runs.model == "LSTM")],
                     runs[runs.experiment == "gru"]])
    if sel.model.nunique() < 2:
        return
    g = sel.groupby("model").agg(acc=("accuracy", "mean"), sd=("accuracy", "std"),
                                 p=("params", "first"), ep=("epoch_time", "mean")).reindex(["LSTM", "GRU"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    c = [COLORS[m] for m in g.index]
    for ax, col, title, fmt in [(axes[0], "acc", "Test aniqligi, %", "{:.2f}"),
                                (axes[1], "p", "Parametrlar soni", "{:,.0f}"),
                                (axes[2], "ep", "Epoxa vaqti, s", "{:.2f}")]:
        v = g[col] * (100 if col == "acc" else 1)
        b = ax.bar(g.index, v, color=c, yerr=g.sd * 100 if col == "acc" else None, capsize=5)
        ax.bar_label(b, labels=[fmt.format(x) for x in v], padding=3)
        ax.set_title(title)
        if col == "acc":
            ax.set_ylim(v.min() - 8, 100)
    fig.suptitle("Qo‘shimcha 1. GRU va LSTM")
    _save(fig, "07_gru_va_lstm.png")


def channels():
    runs = _runs()
    sel = runs[runs.experiment.isin(["main", "acc6"])]
    if "acc6" not in set(sel.experiment):
        return
    g = sel.groupby(["model", "channels"]).accuracy.agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.38
    for k, (ch, lab, alpha) in enumerate([(6, "6 kanal (faqat akselerometr)", 0.55), (9, "9 kanal (+ giroskop)", 1.0)]):
        sub = g[g.channels == ch].set_index("model").reindex(MAIN)
        x = np.arange(3) + (k - 0.5) * w
        b = ax.bar(x, sub["mean"] * 100, w, yerr=sub["std"] * 100, capsize=4,
                   color=[COLORS[m] for m in MAIN], alpha=alpha, edgecolor="k", label=lab)
        ax.bar_label(b, labels=[f"{v:.1f}" for v in sub["mean"] * 100], padding=3, fontsize=9)
    ax.set_xticks(range(3), MAIN)
    ax.set_ylim(g["mean"].min() * 100 - 8, 100)
    ax.set_ylabel("Test aniqligi, %")
    ax.set_title("Qo‘shimcha 2. Kanallar ta’siri")
    ax.legend(loc="lower right")
    _save(fig, "08_kanallar_tasiri.png")


def noise():
    p = RES / "noise.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in MAIN:
        g = df[df.model == name].groupby("sigma").accuracy.agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"] * 100, yerr=g["std"] * 100, marker="o", capsize=3,
                    color=COLORS[name], lw=2, label=name)
    ax.set_xlabel("Shovqin darajasi σ (normallashtirilgan birlikda)")
    ax.set_ylabel("Test aniqligi, %")
    ax.set_title("Qo‘shimcha 3. Shovqinga chidamlilik")
    ax.legend()
    _save(fig, "09_shovqinga_chidamlilik.png")


def data_size():
    runs = _runs()
    sel = runs[runs.experiment.isin(["main", "frac"])]
    if "frac" not in set(sel.experiment):
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in MAIN:
        g = sel[sel.model == name].groupby("fraction").accuracy.agg(["mean", "std"])
        ax.errorbar(g.index * 100, g["mean"] * 100, yerr=g["std"] * 100, marker="o", capsize=3,
                    color=COLORS[name], lw=2, label=name)
    ax.set_xticks([25, 50, 100])
    ax.set_xlabel("Train ma’lumotining ulushi, %")
    ax.set_ylabel("Test aniqligi, %")
    ax.set_title("Qo‘shimcha 4. Ma’lumot hajmi ta’siri")
    ax.legend()
    _save(fig, "10_malumot_hajmi.png")


def hardware():
    p = RES / "monitor_log.csv"
    if not p.exists():
        return
    df = pd.read_csv(p, parse_dates=["time"])
    if len(df) < 5:
        return
    t = (df.time - df.time.iloc[0]).dt.total_seconds() / 60
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    a1.plot(t, df.gpu_temp, color="#C2603A", label="GPU (RTX 2050)")
    a1.plot(t, df.cpu_temp, color="#5B6C8F", label="CPU")
    a1.set_ylabel("Harorat, °C")
    a1.legend()
    a2.plot(t, df.gpu_util, color="#2F7D5B", label="GPU yuklama, %")
    a2.plot(t, df.fan1 / df.fan1.max().clip(min=1) * 100 if df.fan1.notna().any() else t * 0,
            color="#9DB08A", label="Fan, % (maksimumdan)")
    a2.set_ylabel("%")
    a2.set_xlabel("Vaqt, daqiqa")
    a2.legend()
    fig.suptitle("Qo‘shimcha. O‘qitish paytidagi kompyuter holati")
    _save(fig, "11_kompyuter_holati.png")


def make_all():
    print("Grafiklar chizilmoqda...")
    for f in [class_distribution, signal_examples, learning_curves, confusion_matrices,
              accuracy_time_bars, accuracy_vs_inference, gru_vs_lstm, channels, noise,
              data_size, hardware]:
        try:
            f()
        except FileNotFoundError as e:
            print(f"  o'tkazildi {f.__name__}: {e.filename} yo'q")
