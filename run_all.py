"""Barcha tajribalar bitta buyruqda.

    python run_all.py               # asosiy 9 ta o'qitish + 4 ta qo'shimcha tajriba + grafiklar
    python run_all.py --part main   # faqat asosiy taqqoslash
    python run_all.py --quick       # tezkor sinov (2 epoxa, 1 seed)

To'xtab qolsa, qayta ishga tushiring: tugagan o'qitishlar o'tkazib yuboriladi.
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
from src import plots as P
from src.deploy import save_norm_stats
from src.train import set_seed, train_model

ROOT = Path(__file__).resolve().parent
RES, CKPT = ROOT / "results", ROOT / "checkpoints"
(RES / "histories").mkdir(parents=True, exist_ok=True)
(RES / "cm").mkdir(parents=True, exist_ok=True)
CKPT.mkdir(exist_ok=True)
RUNS_CSV = RES / "runs.csv"
LOG = RES / "train_log.txt"

SEEDS = [42, 7, 2024]
MAIN = ["CNN", "LSTM", "CNN-LSTM"]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_runs():
    return pd.read_csv(RUNS_CSV) if RUNS_CSV.exists() else pd.DataFrame()


def run(exp, name, seed, device, channels=None, fraction=1.0, max_epochs=50):
    key = f"{exp}__{name}__ch{len(channels) if channels else 9}__f{fraction}__s{seed}"
    runs = load_runs()
    if len(runs) and key in set(runs["key"]) and (CKPT / f"{key}.pt").exists():
        log(f"o'tkazildi (tayyor): {key}")
        return
    set_seed(seed)
    d = D.prepare(channels=channels, train_fraction=fraction, seed=seed)
    tr, va, _ = D.make_loaders(d, device, batch_size=64, seed=seed)
    in_ch = d["X_train"].shape[-1]
    model = M.build(name, in_ch)
    log(f"=== {key}: {M.count_params(model)} parametr, train {len(d['y_train'])} namuna ===")
    hist, info = train_model(model, tr, va, device, CKPT / f"{key}.pt",
                             max_epochs=max_epochs, tag=f"{name}/s{seed}", log=log)
    met = E.metrics(d["y_test"], E.predict(model, d["X_test"], device))
    log(f"{key}: TEST aniqlik {met['accuracy']:.4f}, macro F1 {met['macro_f1']:.4f}")
    json.dump(hist, open(RES / "histories" / f"{key}.json", "w"))
    np.save(RES / "cm" / f"{key}.npy", met["cm"])
    row = dict(key=key, experiment=exp, model=name, seed=seed, channels=in_ch,
               fraction=fraction, params=M.count_params(model),
               accuracy=met["accuracy"], macro_f1=met["macro_f1"], **info)
    pd.concat([runs, pd.DataFrame([row])], ignore_index=True).to_csv(RUNS_CSV, index=False)


def timing(device):
    """Seed 42 modellari bo'yicha inferens vaqti (GPU va CPU)."""
    rows = []
    for name in MAIN + ["GRU"]:
        p = CKPT / f"{'main' if name in MAIN else 'gru'}__{name}__ch9__f1.0__s42.pt"
        if not p.exists():
            continue
        m = M.build(name)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        gpu = E.inference_ms(m, device) if device.type == "cuda" else np.nan
        cpu = E.inference_ms(m, torch.device("cpu"))
        rows.append(dict(model=name, infer_gpu_ms=gpu, infer_cpu_ms=cpu))
        log(f"inferens {name}: GPU {gpu:.2f} ms, CPU {cpu:.2f} ms")
    pd.DataFrame(rows).to_csv(RES / "inference.csv", index=False)


def summarize():
    runs = load_runs()
    main = runs[runs.experiment == "main"]
    g = main.groupby("model", sort=False)
    s = pd.DataFrame({
        "Parametrlar": g.params.first(),
        "Test aniqligi, %": g.accuracy.agg(lambda v: f"{100 * v.mean():.2f} ± {100 * v.std():.2f}"),
        "Macro F1": g.macro_f1.agg(lambda v: f"{v.mean():.4f} ± {v.std():.4f}"),
        "Epoxa vaqti, s": g.epoch_time.agg(lambda v: f"{v.mean():.2f}"),
        "O‘qitish vaqti, s": g.total_time.agg(lambda v: f"{v.mean():.1f}"),
        "GPU xotira, MB": g.gpu_mem_mb.agg(lambda v: f"{v.mean():.1f}"),
    })
    inf = RES / "inference.csv"
    if inf.exists():
        t = pd.read_csv(inf).set_index("model")
        s["Inferens GPU, ms"] = t.infer_gpu_ms.reindex(s.index).round(2)
        s["Inferens CPU, ms"] = t.infer_cpu_ms.reindex(s.index).round(2)
    s = s.reindex([m for m in MAIN if m in s.index])
    s.to_csv(RES / "summary.csv")
    log("\nNATIJALAR JADVALI\n" + s.to_string())


def noise_test(device):
    """Shovqinga chidamlilik: asosiy modellarni shovqinli test signalida baholash."""
    d = D.prepare()
    rows = []
    for name in MAIN:
        for seed in SEEDS:
            p = CKPT / f"main__{name}__ch9__f1.0__s{seed}.pt"
            if not p.exists():
                continue
            m = M.build(name).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            for sigma in [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
                acc = E.metrics(d["y_test"], E.predict(m, d["X_test"], device, noise_std=sigma, seed=seed))["accuracy"]
                rows.append(dict(model=name, seed=seed, sigma=sigma, accuracy=acc))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "noise.csv", index=False)
    log("Shovqin tajribasi:\n" + df.groupby(["model", "sigma"]).accuracy.mean().unstack().round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "main", "extras", "plots"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # benchmark o'chiq: u algoritm tanlashda ~3 GB vaqtinchalik xotira oladi va
    # GPU xotirasi o'lchovini buzadi; bunday kichik modellarda tezlikka ta'siri sezilmaydi
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(12)
    seeds = SEEDS[:1] if a.quick else SEEDS
    ep = 2 if a.quick else 50
    log(f"Qurilma: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

    if a.part in ("all", "main"):
        for name in MAIN:
            for s in seeds:
                run("main", name, s, device, max_epochs=ep)
        timing(device)
        summarize()
        log(f"Normalizatsiya qiymatlari: {save_norm_stats()}")

    if a.part in ("all", "extras"):
        log("--- Qo'shimcha 1: GRU va LSTM ---")
        for s in seeds:
            run("gru", "GRU", s, device, max_epochs=ep)
        log("--- Qo'shimcha 2: faqat akselerometr (6 kanal) ---")
        for name in MAIN:
            for s in seeds:
                run("acc6", name, s, device, channels=D.ACC_CHANNELS, max_epochs=ep)
        log("--- Qo'shimcha 3: shovqinga chidamlilik ---")
        noise_test(device)
        log("--- Qo'shimcha 4: ma'lumot hajmi (25%, 50%) ---")
        for frac in [0.25, 0.5]:
            for name in MAIN:
                for s in seeds:
                    run("frac", name, s, device, fraction=frac, max_epochs=ep)
        timing(device)
        summarize()

    P.make_all()
    log("TAYYOR. Natijalar: results/, grafiklar: results/figures/")


if __name__ == "__main__":
    main()
