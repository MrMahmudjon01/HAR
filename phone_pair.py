"""Telefonni Wi-Fi orqali QR kod bilan ulash (Android 11+).

    python phone_pair.py

Telefonda: Dasturchi parametrlari → Wi-Fi orqali debugging → "QR kod orqali qurilmani ulash"
→ ekrandagi QR kodni skanerlang. Qolganini skript o'zi bajaradi: adb pair, adb connect.
Telefon oldin ulangan bo'lsa, QR kerak bo'lmaydi: skript to'g'ridan-to'g'ri ulanadi.
"""
import re
import secrets
import subprocess
import time
from pathlib import Path

import qrcode

ROOT = Path(__file__).resolve().parent
QR_PNG = ROOT / "recordings" / "adb_pair_qr.png"


def adb(*args, timeout=15):
    r = subprocess.run(["adb", *args], capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()


def services():
    """adb mdns services → [(nom, xizmat, ip:port)]"""
    out = adb("mdns", "services")
    res = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and "_adb-tls" in parts[1]:
            res.append((parts[0], parts[1], parts[2]))
    return res


def connected():
    out = adb("devices")
    return [l.split()[0] for l in out.splitlines()[1:] if l.strip().endswith("device")]


def try_connect():
    for name, svc, addr in services():
        if svc.startswith("_adb-tls-connect"):
            out = adb("connect", addr)
            print(f"adb connect {addr}: {out}")
            if "connected" in out:
                return True
    return bool(connected())


def main():
    if connected():
        print("Telefon allaqachon ulangan:", connected())
        return
    print("Oldin ulangan telefon qidirilmoqda…")
    for _ in range(3):
        if try_connect():
            print("✓ Ulandi:", connected())
            return
        time.sleep(1)

    name = f"har-{secrets.token_hex(3)}"
    pwd = f"{secrets.randbelow(10**6):06d}"
    data = f"WIFI:T:ADB;S:{name};P:{pwd};;"
    QR_PNG.parent.mkdir(exist_ok=True)
    img = qrcode.make(data, box_size=12, border=3)
    img.save(QR_PNG)
    viewer = subprocess.Popen(["xdg-open", str(QR_PNG)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    qr = qrcode.QRCode(border=1)
    qr.add_data(data)
    qr.print_ascii(invert=True)
    print("\nTelefonda: Dasturchi parametrlari → Wi-Fi orqali debugging (yoqing) →")
    print("           «QR kod orqali qurilmani ulash» → shu QR kodni skanerlang")
    print("Telefon va noutbuk bitta Wi-Fi’da bo‘lsin. Kutilmoqda (5 daqiqa)…")

    paired = False
    t_end = time.time() + 300
    while time.time() < t_end:
        if not paired:
            for sname, svc, addr in services():
                if svc.startswith("_adb-tls-pairing") and sname == name:
                    out = adb("pair", addr, pwd)
                    print(f"adb pair {addr}: {out}")
                    if re.search(r"[Ss]uccessfully paired", out):
                        paired = True
                        print("✓ Juftlandi. Ulanish kutilmoqda…")
        else:
            if try_connect():
                print("✓ Telefon ulandi:", connected())
                print("phone_server.py ishlayotgan bo‘lsa, sahifa telefonda o‘zi ochiladi.")
                QR_PNG.unlink(missing_ok=True)
                return
        time.sleep(1.5)
    print("Vaqt tugadi. Wi-Fi orqali debugging yoqilganini va bitta tarmoqda ekaningizni tekshiring.")


if __name__ == "__main__":
    main()
