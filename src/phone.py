"""Telefon signalini UCI HAR ko'rinishiga keltirish.

Brauzer (DeviceMotion API) beradi:
  accelerationIncludingGravity – m/s², gravitatsiya bilan
  rotationRate (alpha=z, beta=x, gamma=y) – °/s
  ~60 Hz, notekis vaqt oraliqlari

UCI HAR esa: 50 Hz, median + 20 Hz Butterworth filtr, tezlanish g'da,
gravitatsiya 0,3 Hz Butterworth bilan ajratilgan (body = total − gravity),
giroskop rad/s, oyna 128 qadam, 50% ustma-ust.

Qayta ishlash oqim (streaming) shaklida: jonli rejimda ham, yozib olingan
faylni tekshirishda ham bir xil kod ishlaydi.
"""
import numpy as np
from scipy import signal

FS = 50
DT_MS = 1000 / FS
WIN, STEP = 128, 64
G = 9.80665

# UCI'da tik turganda o'rtacha gravitatsiya yo'nalishi (train ma'lumotidan)
UCI_STAND_G = np.array([1.001, -0.163, -0.032])

# Telefon vertikal (tepasi yuqorida), ekrani oldinga qaragan, belda.
# Android o'qlari: x – o'ngga, y – tepaga, z – ekrandan tashqariga.
# UCI'da tik turganda gravitatsiya x o'qida → UCI_x = tel_y, UCI_y = −tel_x, UCI_z = tel_z
REMAP = np.array([[0, 1, 0],
                  [-1, 0, 0],
                  [0, 0, 1]], dtype=np.float64)


def rotation_between(a, b):
    """a vektorni b yo'nalishiga buradigan 3×3 matritsa (Rodrigues formulasi)."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.9999:  # qarama-qarshi: istalgan perpendikulyar o'q atrofida 180°
        axis = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def calibration_from_standing(acc_ms2):
    """Tik turgan holatdagi xom tezlanishlardan (N, 3) kalibrlash matritsasi."""
    g = REMAP @ np.asarray(acc_ms2, float).mean(0) / G
    return rotation_between(g, UCI_STAND_G) @ REMAP, g


class StreamProcessor:
    """Telefon namunalarini qabul qilib, tayyor (128, 9) oynalarni chiqaradi."""

    def __init__(self, rotation=None):
        self.R = REMAP.copy() if rotation is None else np.asarray(rotation, float)
        self.sos_noise = signal.butter(3, 20, fs=FS, output="sos")
        self.sos_grav = signal.butter(3, 0.3, fs=FS, output="sos")
        self.reset()

    def reset(self):
        self.prev = None          # oxirgi xom namuna (t, 6 qiymat)
        self.next_t = None        # 50 Hz to'rning keyingi vaqti
        self.med_tail = None      # median filtr uchun oldingi 2 namuna
        self.zi_noise = None
        self.zi_grav = None
        self.buf = np.zeros((0, 9), np.float32)
        self.since = 0            # oxirgi oynadan beri yangi namunalar
        self.total = 0

    # 1) qayta namunalash: notekis ~60 Hz → aniq 50 Hz (chiziqli interpolyatsiya)
    def _resample(self, t, v):
        out = []
        for ti, vi in zip(t, v):
            if self.prev is None or ti - self.prev[0] > 300 or ti < self.prev[0]:  # boshlanish, uzilish yoki vaqt ortga
                self.prev, self.next_t = (ti, vi), ti
            t0, v0 = self.prev
            while self.next_t <= ti:
                a = 0.0 if ti == t0 else (self.next_t - t0) / (ti - t0)
                out.append(v0 + a * (vi - v0))
                self.next_t += DT_MS
            self.prev = (ti, vi)
        return np.array(out).reshape(-1, 6)

    def push(self, samples):
        """samples: [[t_ms, ax, ay, az, gx, gy, gz], ...] (m/s², °/s).
        Qaytaradi: yangi tayyor oynalar ro'yxati, har biri (128, 9) UCI tartibida."""
        s = np.asarray(samples, float)
        if s.size == 0:
            return []
        x = self._resample(s[:, 0], s[:, 1:7])
        if len(x) == 0:
            return []

        # 2) birliklar va o'qlar: m/s² → g, °/s → rad/s, telefon o'qlari → UCI o'qlari
        acc = x[:, :3] @ self.R.T / G
        gyr = np.deg2rad(x[:, 3:]) @ self.R.T
        y = np.hstack([acc, gyr])

        # 3) median filtr (3 namuna) – oldingi 2 namuna bilan uzluksiz
        ext = y if self.med_tail is None else np.vstack([self.med_tail, y])
        med = signal.medfilt(ext, kernel_size=(3, 1)) if len(ext) >= 3 else ext
        if self.med_tail is None:
            med[0] = ext[0]    # birinchi namunada o'tmish yo'q (medfilt 0 bilan to'ldiradi)
        med[-1] = ext[-1]      # oxirgi namunada kelajak yo'q: o'zini qoldiramiz
        med = med[len(ext) - len(y):]
        self.med_tail = ext[-2:]

        # 4) 20 Hz Butterworth (shovqin), keyin gravitatsiyani 0,3 Hz bilan ajratish
        if self.zi_noise is None:
            self.zi_noise = signal.sosfilt_zi(self.sos_noise)[:, :, None] * med[0]
        f, self.zi_noise = signal.sosfilt(self.sos_noise, med, axis=0, zi=self.zi_noise)
        total = f[:, :3]
        if self.zi_grav is None:
            self.zi_grav = signal.sosfilt_zi(self.sos_grav)[:, :, None] * total[0]
        grav, self.zi_grav = signal.sosfilt(self.sos_grav, total, axis=0, zi=self.zi_grav)
        body = total - grav

        # UCI kanal tartibi: body_acc, body_gyro, total_acc
        rows = np.hstack([body, f[:, 3:], total]).astype(np.float32)
        self.buf = np.vstack([self.buf, rows])[-(WIN * 4):]
        self.since += len(rows)
        self.total += len(rows)

        # 5) oyna: 128 qadam, har 64 qadamda yangi (50% ustma-ust)
        wins = []
        while self.since >= STEP and len(self.buf) >= WIN:
            end = len(self.buf) - (self.since - STEP)
            if end >= WIN:
                wins.append(self.buf[end - WIN:end].copy())
            self.since -= STEP
        return wins


def process_recording(rows, rotation=None, warmup_s=3.0):
    """Butun yozuvni (N, 7) oynalarga bo'ladi. Boshidagi warmup_s soniya tashlanadi
    (gravitatsiya filtri barqarorlashishi uchun)."""
    sp = StreamProcessor(rotation)
    rows = np.asarray(rows, float)
    wins = []
    for i in range(0, len(rows), 30):  # jonli rejimdagidek kichik bo'laklarda
        wins += sp.push(rows[i:i + 30])
    skip = int(np.ceil(max(0, warmup_s * FS - WIN) / STEP))
    return np.array(wins[skip:], np.float32).reshape(-1, WIN, 9)
