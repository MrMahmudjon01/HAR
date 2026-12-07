"""Kunlik harakat tarixi: har bir tanilgan oyna faylga yoziladi, kunlik xulosa shundan hisoblanadi.

recordings/activity_log.csv:  ts (unix soniya), cls (0–5), conf, source
Har bir yangi oyna 1,28 s vaqtni bildiradi (128 qadamli oyna, 50% ustma-ust, 50 Hz).
"""
import csv
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "recordings" / "activity_log.csv"
STEP_S = 1.28
GAP_S = 4.0             # shundan katta uzilish – kuzatuv to'xtagan deb hisoblanadi
ACTIVE = [0, 1, 2]      # yurish, zinadan chiqish, zinadan tushish
PARTS = [("Tun", 0, 6), ("Ertalab", 6, 12), ("Kunduzi", 12, 18), ("Kechqurun", 18, 24)]
ACTIVE_GOAL_S = 30 * 60  # kuniga 30 daqiqa faol harakat


class DayLog:
    def __init__(self):
        self.lock = threading.Lock()
        self.rows = []  # (ts, cls, conf)
        LOG.parent.mkdir(exist_ok=True)
        if LOG.exists():
            with open(LOG) as f:
                for r in csv.DictReader(f):
                    self.rows.append((float(r["ts"]), int(r["cls"]), float(r["conf"])))
        new = not LOG.exists()
        self.f = open(LOG, "a", newline="")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(["ts", "cls", "conf", "source"])
            self.f.flush()

    def add(self, cls, conf, source):
        ts = time.time()
        with self.lock:
            self.rows.append((ts, cls, conf))
            self.w.writerow([f"{ts:.2f}", cls, f"{conf:.3f}", source or ""])
            self.f.flush()

    def summary(self, day=None, classes=None):
        day = day or datetime.now().date()
        start = datetime.combine(day, datetime.min.time()).timestamp()
        end = start + 86400
        with self.lock:
            rows = [r for r in self.rows if start <= r[0] < end]
        now = time.time()

        totals = np.zeros(6)
        hourly = np.zeros((24, 6))
        for ts, c, _ in rows:
            totals[c] += STEP_S
            hourly[int((ts - start) // 3600)][c] += STEP_S

        # Segmentlar: ketma-ket bir xil sinf, uzilish ≤ GAP_S
        segs = []
        for ts, c, _ in rows:
            t0 = ts - STEP_S
            if segs and segs[-1][2] == c and t0 - segs[-1][1] <= GAP_S:
                segs[-1][1] = ts
            else:
                segs.append([t0, ts, c])
        # Qisqa "chaqnashlar"ni (≤ 2 oyna) ikki tomonidagi bir xil sinfga qo'shish
        merged = []
        for s in segs:
            if (len(merged) >= 2 and merged[-1][1] - merged[-1][0] <= 2 * STEP_S + 0.01
                    and merged[-2][2] == s[2] and s[0] - merged[-2][1] <= GAP_S + 3 * STEP_S):
                merged.pop()
                merged[-1][1] = s[1]
            elif merged and merged[-1][2] == s[2] and s[0] - merged[-1][1] <= GAP_S:
                merged[-1][1] = s[1]
            else:
                merged.append(list(s))

        longest = np.zeros(6)
        for a, b, c in merged:
            longest[c] = max(longest[c], b - a)

        current = None
        if merged and now - merged[-1][1] <= 5:
            a, b, c = merged[-1]
            current = dict(cls=c, since_s=round(b - a, 1))

        parts = []
        for name, h0, h1 in PARTS:
            t = hourly[h0:h1].sum(0)
            parts.append(dict(name=name, range=f"{h0:02d}:00–{h1 % 24:02d}:00", totals=t.round(1).tolist(),
                              dominant=int(t.argmax()) if t.sum() > 0 else None, total=round(float(t.sum()), 1)))

        active = float(totals[ACTIVE].sum())
        insights = self._insights(totals, active, longest, current, parts, classes or [str(i) for i in range(6)])

        return dict(
            date=day.isoformat(),
            totals=totals.round(1).tolist(),
            tracked_s=round(float(totals.sum()), 1),
            active_s=round(active, 1),
            active_goal_s=ACTIVE_GOAL_S,
            hourly=hourly.round(1).tolist(),
            parts=parts,
            segments=[[round(a - start, 1), round(b - start, 1), c] for a, b, c in merged][-600:],
            longest=longest.round(1).tolist(),
            current=current,
            first=datetime.fromtimestamp(rows[0][0]).strftime("%H:%M") if rows else None,
            last=datetime.fromtimestamp(rows[-1][0]).strftime("%H:%M") if rows else None,
            now_s=round(now - start, 1),
            insights=insights,
        )

    @staticmethod
    def _insights(totals, active, longest, current, parts, classes):
        out = []
        if totals.sum() == 0:
            return ["Bugun hali ma’lumot yo‘q. Ilovada «Boshlash»ni bosing."]
        pct = min(100, round(active / ACTIVE_GOAL_S * 100))
        if active >= ACTIVE_GOAL_S:
            out.append(f"Bugungi faol harakat maqsadi bajarildi: {fmt(active)} (maqsad 30 daq) ✓")
        else:
            out.append(f"Faol harakat: {fmt(active)}, kunlik 30 daqiqalik maqsadning {pct}%.")
        if current and current["cls"] == 3 and current["since_s"] >= 45 * 60:
            out.append(f"Siz {fmt(current['since_s'])} dan beri o‘tiribsiz: turib biroz yurish tavsiya etiladi.")
        elif longest[3] >= 30 * 60:
            out.append(f"Eng uzun uzluksiz o‘tirish: {fmt(longest[3])}. Har 30–60 daqiqada qisqa tanaffus qiling.")
        act = [(p["totals"][0] + p["totals"][1] + p["totals"][2], p) for p in parts]
        best = max(act, key=lambda x: x[0])
        if best[0] > 0:
            out.append(f"Eng faol vaqtingiz: {best[1]['name'].lower()} ({best[1]['range']}).")
        top = int(totals.argmax())
        out.append(f"Bugun eng ko‘p: {classes[top].lower()}, {fmt(totals[top])}.")
        return out


def fmt(s):
    s = int(round(s))
    if s < 60:
        return f"{s} s"
    m = s // 60
    if m < 60:
        return f"{m} daq"
    return f"{m // 60} soat {m % 60} daq" if m % 60 else f"{m // 60} soat"
