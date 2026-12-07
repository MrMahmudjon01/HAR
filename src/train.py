"""Bitta modelni o'qitish: Adam, early stopping, ReduceLROnPlateau, gradient clipping."""
import random
import time

import numpy as np
import torch
from torch import nn

from . import hw


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def run_eval(model, loader, loss_fn):
    model.eval()
    tot_loss, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        out = model(xb)
        tot_loss += loss_fn(out, yb).item() * len(yb)
        correct += (out.argmax(1) == yb).sum().item()
        n += len(yb)
    return tot_loss / n, correct / n


def train_model(model, train_dl, val_dl, device, ckpt_path=None,
                max_epochs=50, patience=8, lr=1e-3, tag="", log=print,
                augment=None, weight_decay=0.0, label_smoothing=0.0, select="loss",
                on_epoch_end=None, class_weight=None):
    """Standart qiymatlar asosiy tajribadagi bilan bir xil (Adam, oddiy CE, val loss bo'yicha tanlash).
    v2 uchun: augment(xb) – batch'ni o'zgartiruvchi funksiya, weight_decay>0 → AdamW,
    label_smoothing, select="acc" – eng yaxshi val aniqlik bo'yicha saqlash."""
    model.to(device)
    opt = (torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) if weight_decay > 0
           else torch.optim.Adam(model.parameters(), lr=lr))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    train_loss_fn = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=label_smoothing)
    loss_fn = nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    hist = dict(train_loss=[], train_acc=[], val_loss=[], val_acc=[], epoch_time=[], lr=[])
    best_loss, best_state, bad = float("inf"), None, 0
    t_start = time.perf_counter()

    for ep in range(1, max_epochs + 1):
        model.train()
        t0 = time.perf_counter()
        tot_loss, correct, n = 0.0, 0, 0
        for xb, yb in train_dl:
            opt.zero_grad(set_to_none=True)
            if augment is not None:
                xb = augment(xb)
            out = model(xb)
            loss = train_loss_fn(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            # GPU'da yig'iladi: har qadamda .item() CPU'ni GPU'ni kutishga majburlaydi
            tot_loss = tot_loss + loss.detach() * len(yb)
            correct = correct + (out.argmax(1) == yb).sum()
            n += len(yb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_time = time.perf_counter() - t0

        vl, va = run_eval(model, val_dl, loss_fn)
        if on_epoch_end is not None:
            on_epoch_end(ep)          # masalan, harorat himoyasi (epoxa vaqtiga qo'shilmaydi)
        sched.step(vl)
        tot_loss, correct = float(tot_loss), float(correct)
        for k, v in zip(hist, (tot_loss / n, correct / n, vl, va, ep_time, opt.param_groups[0]["lr"])):
            hist[k].append(v)

        mark = ""
        score = vl if select == "loss" else -va + vl * 1e-3   # acc: aniqlik, teng bo'lsa kichik loss
        if score < best_loss - 1e-4:
            best_loss, bad, mark = score, 0, " *"
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        log(f"{tag} ep {ep:2d} | train {correct / n:.3f} | val {va:.3f} loss {vl:.3f} | "
            f"{ep_time:4.1f}s | {hw.short_line()}{mark}")
        if bad >= patience:
            log(f"{tag} early stopping: {ep}-epoxa")
            break

    model.load_state_dict(best_state)
    if ckpt_path:
        torch.save(best_state, ckpt_path)
    info = dict(
        epochs=len(hist["val_loss"]),
        best_epoch=int(np.argmin(hist["val_loss"])) + 1,
        total_time=time.perf_counter() - t_start,
        epoch_time=float(np.mean(hist["epoch_time"])),
        gpu_mem_mb=(torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else 0.0,
    )
    return hist, info
