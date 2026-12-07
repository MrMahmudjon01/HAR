"""Baholash: aniqlik, macro F1, xatoliklar matritsasi, inferens tezligi."""
import copy
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


@torch.no_grad()
def predict(model, X, device, batch=1024, noise_std=0.0, seed=0):
    model.eval()
    X = torch.as_tensor(X, device=device)
    if noise_std > 0:
        g = torch.Generator(device=device).manual_seed(seed)
        X = X + noise_std * torch.randn(X.shape, device=device, generator=g)
    preds = [model(X[i:i + batch]).argmax(1).cpu() for i in range(0, len(X), batch)]
    return torch.cat(preds).numpy()


def metrics(y_true, y_pred):
    return dict(
        accuracy=accuracy_score(y_true, y_pred),
        macro_f1=f1_score(y_true, y_pred, average="macro"),
        cm=confusion_matrix(y_true, y_pred, labels=range(6)),
    )


@torch.no_grad()
def inference_ms(model, device, in_ch=9, warmup=50, runs=200):
    """1 ta namunani (1, 128, C) tanish vaqti, ms. Avval qizdirish, keyin o'rtacha.
    CPU'da 1 oqimda o'lchanadi: telefondagi real vaqt sharoitiga yaqinroq."""
    threads = torch.get_num_threads()
    if device.type == "cpu":
        torch.set_num_threads(1)
    m = copy.deepcopy(model).to(device).eval()
    x = torch.randn(1, 128, in_ch, device=device)
    for _ in range(warmup):
        m(x)
    times = []
    for _ in range(runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    torch.set_num_threads(threads)
    return float(np.mean(times))
