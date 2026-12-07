"""Telefonda jonli sinash: telefon brauzeri sensor ma'lumotini noutbukka yuboradi,
noutbuk harakatni uchala model bilan taniydi va natijani ko'rsatadi:
  - noutbuk brauzerida: http://localhost:8765/dashboard  (real vaqt tahlil paneli)
  - telefonda:          http://localhost:8765            (boshqaruv sahifasi)
  - shu terminalda:     qisqa holat

Ulanish (Wi-Fi orqali debugging):
  1) Telefonda: Dasturchi parametrlari → Wi-Fi orqali debugging (Wireless debugging) → yoqish
  2) Birinchi marta: "Kod orqali ulash" → adb pair <IP>:<PORT> <KOD>
  3) adb connect <IP>:<PORT>   (Wireless debugging oynasidagi asosiy port)
  4) python phone_server.py    → adb reverse avtomatik, telefonda sahifa, noutbukda dashboard ochiladi

localhost xavfsiz manzil hisoblanadi, shuning uchun Chrome sensorlarga HTTPS'siz ruxsat beradi.
"""
import argparse
import csv
import json
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src import data as D
from src import phone as PH
from src import phone_link
from src.daylog import DayLog
from src.deploy import MAIN, Predictor

ROOT = Path(__file__).resolve().parent
REC = ROOT / "recordings"
CALIB = REC / "calibration.json"
PAGES = {"/": ROOT / "static" / "phone.html", "/index.html": ROOT / "static" / "phone.html",
         "/dashboard": ROOT / "static" / "dashboard.html"}
KEYS = MAIN + ["all"]                  # "all" = uchala model ansambli
WIN_SEC = PH.STEP / PH.FS              # har bir yangi oyna 1,28 s


class State:
    def __init__(self, selected):
        self.lock = threading.Lock()
        self.preds = {n: Predictor(n) for n in MAIN}   # har biri 3 seed o'rtachasi
        self.selected = selected
        self.rotation = None
        if CALIB.exists():
            self.rotation = np.array(json.loads(CALIB.read_text())["rotation"])
        self.proc = PH.StreamProcessor(self.rotation)
        self.raw_times = deque(maxlen=200)
        self.last_data = 0.0
        self.rec_file = self.rec_writer = None
        self.rec_label, self.rec_path, self.rec_count = None, None, 0
        self.gravity = None
        self.adb_msg = "adb tekshirilmoqda…"
        self.source = None
        self.daylog = DayLog()
        self.reset_session()

    def reset_session(self):
        self.recent = {k: deque(maxlen=3) for k in KEYS}   # silliqlash: oxirgi 3 oyna
        self.probs = {k: np.zeros(6) for k in KEYS}
        self.ms = {n: 0.0 for n in MAIN}
        self.timeline = deque(maxlen=400)                  # (vaqt, sinf, ishonch, [har model sinfi])
        self.durations = np.zeros(6)
        self.agree = [0, 0]                                # uchala model bir xil javob bergan oynalar
        self.t0 = time.time()

    def activity(self, key=None):
        p = self.probs[key or self.selected]
        return D.CLASSES[int(p.argmax())] if p.any() else "—"

    def hz(self):
        t = self.raw_times
        return (len(t) - 1) / ((t[-1] - t[0]) / 1000) if len(t) > 10 and t[-1] > t[0] else 0.0


S: State = None


def classify(w):
    out = {}
    for n, P in S.preds.items():
        t = time.perf_counter()
        out[n] = P.predict_proba(w[None])[0]
        S.ms[n] = 0.8 * S.ms[n] + 0.2 * (time.perf_counter() - t) * 1000 if S.ms[n] else (time.perf_counter() - t) * 1000
    out["all"] = np.mean([out[n] for n in MAIN], 0)
    for k in KEYS:
        S.recent[k].append(out[k])
        S.probs[k] = np.mean(S.recent[k], 0)
    sel = S.probs[S.selected]
    c = int(sel.argmax())
    per = [int(S.probs[n].argmax()) for n in MAIN]
    S.durations[c] += WIN_SEC
    S.agree[0] += len(set(per)) == 1
    S.agree[1] += 1
    S.timeline.append((round(time.time() - S.t0, 2), c, round(float(sel[c]), 3), per))
    S.daylog.add(c, float(sel[c]), S.source)


def handle_data(body):
    samples = body.get("samples", [])
    src = body.get("source", "web")
    with S.lock:
        # Bir vaqtda faqat bitta manba (ilova yoki brauzer): ularning vaqt hisoblari har xil,
        # aralashsa signal buziladi. Faol manba 3 s jim tursa, boshqasiga o'tiladi.
        if src != S.source:
            if time.time() - S.last_data < 3.0:
                return dict(activity=S.activity(), probs=S.probs[S.selected].round(3).tolist(),
                            classes=D.CLASSES, hz=round(S.hz(), 1), windows=S.proc.total // PH.STEP,
                            calibrated=S.rotation is not None, recording=S.rec_label, rec_seconds=0,
                            ignored=f"{S.source} manbasi faol")
            S.source = src
            S.proc = PH.StreamProcessor(S.rotation)
            S.raw_times.clear()
        for row in samples:
            S.raw_times.append(row[0])
        if samples:
            S.last_data = time.time()
            S.gravity = (S.proc.R @ np.mean(np.asarray(samples)[:, 1:4], 0) / PH.G).round(2).tolist()
        if S.rec_writer is not None:
            S.rec_writer.writerows(samples)
            S.rec_count += len(samples)
        for w in S.proc.push(samples):
            classify(w)
        p = S.probs[S.selected]
        return dict(activity=S.activity(), probs=p.round(3).tolist(), classes=D.CLASSES,
                    hz=round(S.hz(), 1), windows=S.proc.total // PH.STEP,
                    calibrated=S.rotation is not None, recording=S.rec_label,
                    rec_seconds=round(S.rec_count / max(S.hz(), 1), 1))


def handle_state(_body=None):
    """Dashboard uchun to'liq holat."""
    with S.lock:
        buf = S.proc.buf[-250:]                      # oxirgi 5 s, 50 Hz
        return dict(
            classes=D.CLASSES,
            selected=S.selected,
            activity=S.activity(),
            confidence=round(float(S.probs[S.selected].max()), 3),
            probs=S.probs[S.selected].round(3).tolist(),
            models={n: dict(activity=S.activity(n), probs=S.probs[n].round(3).tolist(),
                            confidence=round(float(S.probs[n].max()), 3),
                            ms=round(S.ms[n] if n in S.ms else sum(S.ms.values()), 2))
                    for n in KEYS},
            signal=dict(body_acc=buf[:, 0:3].round(3).tolist(), gyro=buf[:, 3:6].round(3).tolist(),
                        total_acc=buf[:, 6:9].round(3).tolist()),
            timeline=list(S.timeline)[-120:],
            durations=S.durations.round(1).tolist(),
            agreement=round(S.agree[0] / S.agree[1], 3) if S.agree[1] else None,
            windows=S.proc.total // PH.STEP,
            session_s=round(time.time() - S.t0, 1),
            hz=round(S.hz(), 1),
            connected=time.time() - S.last_data < 2.0,
            calibrated=S.rotation is not None,
            gravity=S.gravity,
            adb=S.adb_msg,
            source={'app': 'ilova', 'web': 'brauzer'}.get(S.source, '—'),
            recording=S.rec_label,
            rec_seconds=round(S.rec_count / max(S.hz(), 1), 1),
        )


def handle_summary():
    """Ilova va dashboard uchun bugungi xulosa + hozirgi holat."""
    summ = S.daylog.summary(classes=D.CLASSES)
    with S.lock:
        summ.update(
            classes=D.CLASSES,
            activity=S.activity(),
            confidence=round(float(S.probs[S.selected].max()), 3),
            connected=time.time() - S.last_data < 2.0,
            source={"app": "ilova", "web": "brauzer"}.get(S.source, "—"),
            hz=round(S.hz(), 1),
            calibrated=S.rotation is not None,
        )
    return summ


def handle_select(body):
    with S.lock:
        if body.get("model") in KEYS:
            S.selected = body["model"]
        if body.get("reset"):
            S.reset_session()
    return dict(ok=True, selected=S.selected)


def handle_calibrate(body):
    """5 soniya tik turgan holatdagi gravitatsiyadan telefon yo'nalishini aniqlaydi.
    Telefon vertikal turmagan bo'lsa (35° dan ko'p og'ish), kalibrlash qabul qilinmaydi."""
    acc = np.asarray(body["samples"])[:, 1:4]
    if len(acc) < 50:
        return dict(ok=False, warning="Kalibrlash uchun ma’lumot yetarli emas: 5 soniya kuting")
    R, g = PH.calibration_from_standing(acc)
    u = PH.UCI_STAND_G / np.linalg.norm(PH.UCI_STAND_G)
    tilt = float(np.degrees(np.arccos(np.clip(np.dot(g / np.linalg.norm(g), u), -1, 1))))
    if tilt > 35:
        return dict(ok=False, tilt_deg=round(tilt, 1), measured_g=np.round(g, 3).tolist(),
                    warning=f"Qabul qilinmadi: telefon {tilt:.0f}° og‘gan. Belga vertikal qo‘yib, tik turib qayta bosing")
    with S.lock:
        S.rotation = R
        S.proc = PH.StreamProcessor(R)
        S.reset_session()
        REC.mkdir(exist_ok=True)
        CALIB.write_text(json.dumps(dict(rotation=R.tolist(), measured_g=g.tolist(), tilt_deg=tilt,
                                         time=datetime.now().isoformat()), indent=2))
    return dict(ok=True, measured_g=np.round(g, 3).tolist(), tilt_deg=round(tilt, 1), warning="")


def handle_record(body):
    with S.lock:
        if body.get("action") == "start":
            REC.mkdir(exist_ok=True)
            lab = int(body["label"])
            name = f"{datetime.now():%Y%m%d_%H%M%S}_{lab}_{D.CLASSES[lab].replace('‘', '').replace(' ', '_')}.csv"
            S.rec_path = REC / name
            S.rec_file = open(S.rec_path, "w", newline="")
            S.rec_writer = csv.writer(S.rec_file)
            S.rec_writer.writerow(["t_ms", "ax", "ay", "az", "gx", "gy", "gz"])
            S.rec_label, S.rec_count = D.CLASSES[lab], 0
            return dict(ok=True, file=name)
        if S.rec_file:
            S.rec_file.close()
        out = dict(ok=True, file=S.rec_path.name if S.rec_path else None, samples=S.rec_count)
        S.rec_file = S.rec_writer = S.rec_label = None
        return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, data, ctype="application/json"):
        b = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in PAGES:
            self._send(200, PAGES[self.path].read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self._send(200, handle_state())
        elif self.path.startswith("/api/summary"):
            self._send(200, handle_summary())
        else:
            self._send(404, {"error": "topilmadi"})

    def do_POST(self):
        routes = {"/api/data": handle_data, "/api/calibrate": handle_calibrate,
                  "/api/record": handle_record, "/api/select": handle_select}
        fn = routes.get(self.path)
        if not fn:
            return self._send(404, {"error": "topilmadi"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            self._send(200, fn(body))
        except Exception as e:
            self._send(400, {"error": str(e)})


def adb(*args):
    try:
        r = subprocess.run(["adb", *args], capture_output=True, text=True, timeout=10)
        return r.returncode == 0, (r.stdout + r.stderr).strip()
    except Exception as e:
        return False, str(e)


def adb_watcher(port, open_page):
    """Har 3 soniyada: telefonni topish va ulash (USB → eslab qolingan IP → mDNS → skaner),
    so'ng adb reverse va sahifani telefonda ochish. Uzilib qolsa, o'zi qayta ulanadi."""
    done = set()
    last_scan = 0.0
    while True:
        do_scan = time.time() - last_scan > 30          # tarmoq skaneri 30 s da bir marta
        serial, how = phone_link.ensure_connected(log=lambda m: setattr(S, "adb_msg", m), scan=do_scan)
        if do_scan:
            last_scan = time.time()
        devs = {s for s, _ in phone_link.devices()}
        if not devs:
            S.adb_msg = how
        for dev in devs - done:
            ok, out = adb("-s", dev, "reverse", f"tcp:{port}", f"tcp:{port}")
            if ok:
                if open_page:
                    adb("-s", dev, "shell", "am", "start", "-a", "android.intent.action.VIEW",
                        "-d", f"http://localhost:{port}")
                done.add(dev)
            else:
                S.adb_msg = f"adb reverse xato: {out[:80]}"
        if devs:
            S.adb_msg = f"Telefon ulangan: {how} ({', '.join(sorted(devs))})"
        done &= devs
        time.sleep(3)


def render():
    with S.lock:
        t = Table.grid(padding=(0, 2))
        p = S.probs[S.selected]
        act = S.activity()
        for c, v in zip(D.CLASSES, p):
            n = int(v * 40)
            style = "bold green" if c == act else "grey62"
            t.add_row(Text(f"{c:16s}", style=style), Text("█" * n + "░" * (40 - n), style=style), f"{v * 100:5.1f}%")
        per = "   ".join(f"{n}: {S.activity(n)}" for n in MAIN)
        info = (f"{per}\nTelefon: {'ulangan' if time.time() - S.last_data < 2 else 'ma’lumot yo‘q'}, "
                f"{S.hz():.0f} Hz | oynalar: {S.proc.total // PH.STEP} | "
                f"kalibrlangan: {'ha' if S.rotation is not None else 'yo‘q'}")
        info += f"\nadb: {S.adb_msg}"
        if S.rec_label:
            info += f"\n[bold red]● YOZILMOQDA:[/] {S.rec_label}, {S.rec_count} namuna"
    return Group(Panel(Text(f"  {act}  ", style="bold white on dark_green", justify="center"),
                       title=f"Hozirgi harakat ({'ansambl' if S.selected == 'all' else S.selected})"),
                 Panel(t), Panel(Text.from_markup(info)))


def main():
    global S
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", choices=KEYS, help="asosiy ko'rsatiladigan model")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true", help="telefonda sahifani avtomatik ochmaslik")
    ap.add_argument("--no-dashboard", action="store_true", help="noutbukda dashboardni ochmaslik")
    a = ap.parse_args()

    S = State(a.model)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"Server: http://localhost:{a.port}   Dashboard: http://localhost:{a.port}/dashboard")
    threading.Thread(target=adb_watcher, args=(a.port, not a.no_open), daemon=True).start()
    if not a.no_dashboard:
        subprocess.Popen(["xdg-open", f"http://localhost:{a.port}/dashboard"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    try:
        with Live(render(), refresh_per_second=4, screen=False) as live:
            while True:
                time.sleep(0.25)
                live.update(render())
    except KeyboardInterrupt:
        pass
    finally:
        if S.rec_file:
            S.rec_file.close()
        srv.shutdown()


if __name__ == "__main__":
    main()
