"""Augmentation: o'qitishda signalni sun'iy o'zgartirish (faqat v2 tajribada).

Normallashtirilgan batch avval xom birliklarga (g, rad/s) qaytariladi, keyin:
  1) tasodifiy 3D burilish – telefon belda biroz boshqacha burchakda turganini taqlid qiladi.
     Bir xil burilish body_acc, giroskop va total_acc uchligiga qo'llanadi (fizik jihatdan to'g'ri);
  2) masshtab – sensor kalibrovkasidagi kichik farqlar;
  3) shovqin – sensor shovqini.
Keyin yana normallashtiriladi.
"""
import math

import numpy as np
import torch

TRIPLETS = (slice(0, 3), slice(3, 6), slice(6, 9))   # body_acc, body_gyro, total_acc


def random_rotations(n, max_deg, device, gen=None, exact=False):
    """n ta tasodifiy burilish matritsasi: o'q tasodifiy, burchak ±max_deg (exact=True – aynan max_deg)."""
    axis = torch.randn(n, 3, device=device, generator=gen)
    axis = axis / axis.norm(dim=1, keepdim=True)
    if exact:
        ang = torch.full((n,), math.radians(max_deg), device=device)
    else:
        ang = (torch.rand(n, device=device, generator=gen) * 2 - 1) * math.radians(max_deg)
    K = torch.zeros(n, 3, 3, device=device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    K = K - K.transpose(1, 2)
    I = torch.eye(3, device=device).expand(n, 3, 3)
    s, c = ang.sin()[:, None, None], ang.cos()[:, None, None]
    return I + s * K + (1 - c) * (K @ K)


def rotate_raw(raw, R):
    out = raw.clone()
    for sl in TRIPLETS:
        if raw.shape[-1] >= sl.stop:
            out[..., sl] = raw[..., sl] @ R.transpose(1, 2)
    return out


class Augmenter:
    def __init__(self, mean, std, device, rot_deg=30.0, scale=0.05, noise=0.03):
        self.mean = torch.as_tensor(mean, device=device).reshape(1, 1, -1)
        self.std = torch.as_tensor(std, device=device).reshape(1, 1, -1)
        self.rot, self.scale, self.noise, self.device = rot_deg, scale, noise, device

    def __call__(self, x):
        B = x.shape[0]
        raw = x * self.std + self.mean
        if self.rot > 0:
            raw = rotate_raw(raw, random_rotations(B, self.rot, self.device))
        if self.scale > 0:
            s = 1 + (torch.rand(B, 1, 1, device=self.device) * 2 - 1) * self.scale
            raw = raw * s
        x = (raw - self.mean) / self.std
        if self.noise > 0:
            x = x + self.noise * torch.randn_like(x)
        return x


def rotate_normalized(X, mean, std, deg, seed=0, device="cpu"):
    """Test/val uchun: har bir oynani aynan `deg` gradusga (tasodifiy o'q) burib, qayta normallashtirish."""
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.as_tensor(X, device=device)
    m = torch.as_tensor(mean, device=device).reshape(1, 1, -1)
    s = torch.as_tensor(std, device=device).reshape(1, 1, -1)
    raw = x * s + m
    R = random_rotations(len(x), deg, device, gen=g, exact=True)
    return ((rotate_raw(raw, R) - m) / s).cpu().numpy().astype(np.float32)
