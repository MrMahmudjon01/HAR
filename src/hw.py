"""Kompyuter holatini o'qish: GPU/CPU harorati, fanlar, yuklama, xotira, quvvat.

monitor.py va train.py shu funksiyalardan foydalanadi.
"""
import subprocess
from pathlib import Path

import psutil

HWMON = Path("/sys/class/hwmon")


def _hwmon(name):
    for d in HWMON.glob("hwmon*"):
        try:
            if (d / "name").read_text().strip() == name:
                return d
        except OSError:
            pass
    return None


def _read(path, scale=1.0):
    try:
        return int(Path(path).read_text().strip()) / scale
    except (OSError, ValueError):
        return None


def gpu_stats():
    """NVIDIA GPU: harorat, yuklama, xotira, quvvat, chastota."""
    q = "temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm,fan.speed,clocks_throttle_reasons.active"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        ).stdout.strip().split(", ")
    except Exception:
        return {}
    num = lambda v: float(v) if v.replace(".", "", 1).isdigit() else None
    return dict(
        gpu_temp=num(out[0]), gpu_util=num(out[1]),
        gpu_mem=num(out[2]), gpu_mem_total=num(out[3]),
        gpu_power=num(out[4]), gpu_clock=num(out[5]),
        gpu_fan=num(out[6]), gpu_throttle=out[7] if len(out) > 7 else "",
    )


def system_stats():
    """CPU harorati, fanlar (RPM), CPU/RAM yuklamasi, zaryad holati."""
    d = {}
    k10 = _hwmon("k10temp")
    d["cpu_temp"] = _read(k10 / "temp1_input", 1000) if k10 else None
    amd = _hwmon("amdgpu")
    d["igpu_temp"] = _read(amd / "temp1_input", 1000) if amd else None
    nv = _hwmon("nvme")
    d["ssd_temp"] = _read(nv / "temp1_input", 1000) if nv else None
    hp = _hwmon("hp")
    d["fan1"] = _read(hp / "fan1_input") if hp else None
    d["fan2"] = _read(hp / "fan2_input") if hp else None
    d["cpu_util"] = psutil.cpu_percent(interval=None)
    d["cpu_freq"] = psutil.cpu_freq().current if psutil.cpu_freq() else None
    vm = psutil.virtual_memory()
    d["ram_used"], d["ram_total"] = vm.used / 2**30, vm.total / 2**30
    bat = psutil.sensors_battery()
    d["battery"] = bat.percent if bat else None
    d["plugged"] = bat.power_plugged if bat else None
    return d


def snapshot():
    return {**gpu_stats(), **system_stats()}


def short_line():
    """O'qitish jurnali uchun qisqa satr."""
    g = gpu_stats()
    s = system_stats()
    f = lambda v, fmt: (fmt % v) if v is not None else "–"
    return (f"GPU {f(g.get('gpu_temp'), '%.0f')}°C {f(g.get('gpu_util'), '%.0f')}% "
            f"{f(g.get('gpu_power'), '%.1f')}W | CPU {f(s['cpu_temp'], '%.0f')}°C | "
            f"fan {f(s['fan1'], '%.0f')}/{f(s['fan2'], '%.0f')} rpm")


def thermal_guard(hot=88.0, cool=80.0, log=print, check_every=5.0):
    """Epoxa oxirida chaqiriladi: CPU `hot` °C dan oshsa, `cool` °C gacha sovishini kutadi."""
    import time

    def guard(_ep=None):
        t = system_stats().get("cpu_temp")
        if t is None or t < hot:
            return
        log(f"  🌡 CPU {t:.0f}°C ≥ {hot:.0f}°C – o'qitish to'xtatildi, {cool:.0f}°C gacha sovishi kutilmoqda…")
        t0 = time.time()
        while True:
            time.sleep(check_every)
            t = system_stats().get("cpu_temp")
            if t is None or t <= cool:
                break
        log(f"  ✓ CPU {t:.0f}°C – davom etilmoqda ({time.time() - t0:.0f} s kutildi)")
    return guard
