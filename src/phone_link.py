"""Telefon bilan doimiy aloqa: telefonni o'zi topadi va ulaydi.

Tartib (birinchi ishlagani ishlatiladi):
  1. USB orqali ulangan bo'lsa – darhol ishlaydi. Shu payt telefon 5555 portga
     o'tkaziladi (adb tcpip 5555) va Wi-Fi IP'si eslab qolinadi: kabelni uzgandan
     keyin ham Wi-Fi orqali ulanish davom etadi.
  2. Eslab qolingan IP:5555 va IP:<wireless debugging porti>.
  3. mDNS (Wireless debugging o'zini e'lon qiladi; firewall 5353/udp ni o'tkazsa ishlaydi).
  4. Lokal tarmoqni 5555 port bo'yicha skanerlash (IP o'zgargan bo'lsa).

Ma'lumotlar ~/.config/har_phone.json da saqlanadi.
"""
import asyncio
import ipaddress
import json
import re
import socket
import subprocess
from pathlib import Path

CONFIG = Path.home() / ".config" / "har_phone.json"
TCPIP_PORT = 5555


def adb(*args, timeout=10):
    try:
        r = subprocess.run(["adb", *args], capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0, (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except FileNotFoundError:
        return False, "adb o'rnatilmagan"


def load():
    try:
        return json.loads(CONFIG.read_text())
    except (OSError, ValueError):
        return {}


def save(cfg):
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))


def devices():
    """[(serial, transport)] – transport: 'usb' yoki 'wifi'."""
    ok, out = adb("devices", "-l")
    res = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            res.append((parts[0], "usb" if "usb:" in line else "wifi"))
    return res


def phone_wifi_ip(serial):
    ok, out = adb("-s", serial, "shell", "ip", "-4", "addr", "show", "wlan0")
    m = re.search(r"inet (\d+\.\d+\.\d+\.\d+)", out)
    return m.group(1) if m else None


def phone_ssid(serial):
    ok, out = adb("-s", serial, "shell", "cmd", "wifi", "status")
    m = re.search(r'connected to "([^"]*)"', out)
    return m.group(1) if m else None


def port_open(ip, port, timeout=0.8):
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def try_connect(addr):
    ok, out = adb("connect", addr, timeout=8)
    return "connected to" in out


def prepare_from_usb(serial, log=print):
    """USB ulangan paytda: 5555 portni yoqish va telefon ma'lumotlarini saqlash."""
    cfg = load()
    ip = phone_wifi_ip(serial)
    hw_serial = serial
    cfg.update(serial=hw_serial, last_ip=ip or cfg.get("last_ip"), ssid=phone_ssid(serial))
    ok, model = adb("-s", serial, "shell", "getprop", "ro.product.model")
    if ok:
        cfg["model"] = model
    # Telefonning o'zidan so'raymiz: adbd 5555 da tinglayaptimi (tcpip faqat bir marta,
    # chunki u adbd'ni qayta ishga tushiradi va USB ulanishi bir lahzaga uziladi)
    ok, prop = adb("-s", serial, "shell", "getprop", "service.adb.tcp.port")
    if prop.strip() != str(TCPIP_PORT):
        adb("-s", serial, "tcpip", str(TCPIP_PORT))
        log(f"USB: telefon {TCPIP_PORT} portga o‘tkazildi (Wi-Fi IP {ip})")
    save(cfg)
    return cfg


def mdns_connect():
    ok, out = adb("mdns", "services")
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1].startswith("_adb-tls-connect"):
            if try_connect(parts[2]):
                return parts[2]
    return None


async def _scan(hosts, port):
    sem = asyncio.Semaphore(256)

    async def probe(h):
        async with sem:
            try:
                _, w = await asyncio.wait_for(asyncio.open_connection(h, port), 0.7)
                w.close()
                return h
            except Exception:
                return None

    return [h for h in await asyncio.gather(*[probe(h) for h in hosts]) if h]


def local_subnet():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.168.0.1", 1))
            ip = s.getsockname()[0]
        return ipaddress.ip_network(f"{ip}/24", strict=False), ip
    except OSError:
        return None, None


def ensure_connected(log=print, scan=True):
    """Telefonni ulaydi. Qaytaradi: (serial yoki None, izoh)."""
    devs = devices()
    usb = [s for s, t in devs if t == "usb"]
    wifi = [s for s, t in devs if t == "wifi"]
    if usb:
        prepare_from_usb(usb[0], log)
        return usb[0], "USB"
    if wifi:
        return wifi[0], "Wi-Fi"

    cfg = load()
    ip = cfg.get("last_ip")
    candidates = []
    if ip:
        candidates.append(f"{ip}:{TCPIP_PORT}")
        if cfg.get("tls_port"):
            candidates.append(f"{ip}:{cfg['tls_port']}")
    for addr in candidates:
        h, p = addr.split(":")
        if port_open(h, int(p)) and try_connect(addr):
            return addr, "Wi-Fi (eslab qolingan IP)"

    addr = mdns_connect()
    if addr:
        cfg.update(last_ip=addr.split(":")[0], tls_port=int(addr.split(":")[1]))
        save(cfg)
        return addr, "Wi-Fi (mDNS)"

    if scan:
        net, me = local_subnet()
        if net:
            hosts = [str(h) for h in net.hosts() if str(h) != me]
            for h in asyncio.run(_scan(hosts, TCPIP_PORT)):
                if try_connect(f"{h}:{TCPIP_PORT}"):
                    cfg["last_ip"] = h
                    save(cfg)
                    return f"{h}:{TCPIP_PORT}", "Wi-Fi (tarmoq skaneri)"
    hint = ("Telefon topilmadi. Bir marta USB bilan ulang (keyin uzsa bo‘ladi) yoki "
            "telefon va noutbuk bitta Wi-Fi’da ekanini tekshiring")
    if cfg.get("last_ip") and not port_open(cfg["last_ip"], TCPIP_PORT):
        hint += f". Oxirgi IP {cfg['last_ip']} javob bermayapti: telefon qayta yoqilgan bo‘lsa, USB bilan bir marta ulang"
    return None, hint


if __name__ == "__main__":
    serial, how = ensure_connected()
    print("Natija:", serial, "|", how)
    print("Saqlangan:", load())
