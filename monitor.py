"""Jonli monitoring: GPU/CPU harorati, fanlar, yuklama, xotira va o'qitish jarayoni.

    python monitor.py

Har 2 soniyada yangilanadi va results/monitor_log.csv ga yozib boradi
(keyin plots.py undan "kompyuter holati" grafigini chizadi). Chiqish: Ctrl+C.
"""
import csv
import time
from datetime import datetime
from pathlib import Path

import psutil
from rich import box
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src import hw

ROOT = Path(__file__).resolve().parent
LOG_CSV = ROOT / "results" / "monitor_log.csv"
TRAIN_LOG = ROOT / "results" / "train_log.txt"
FIELDS = ["time", "gpu_temp", "gpu_util", "gpu_mem", "gpu_power", "gpu_clock",
          "cpu_temp", "igpu_temp", "ssd_temp", "fan1", "fan2", "cpu_util", "ram_used", "plugged"]


def color_temp(v, warn=75, hot=87):
    if v is None:
        return Text("–")
    c = "green" if v < warn else "yellow" if v < hot else "bold red"
    return Text(f"{v:.0f} °C", style=c)


def bar(pct, width=24, style="green"):
    if pct is None:
        return Text("–")
    n = int(round(pct / 100 * width))
    return Text("█" * n, style=style) + Text("░" * (width - n), style="grey37") + Text(f" {pct:5.1f}%")


def render(s, peak):
    t = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold cyan", expand=True)
    t.add_column("Qurilma", style="bold")
    t.add_column("Harorat")
    t.add_column("Yuklama", ratio=2)
    t.add_column("Qo‘shimcha")

    gm = f"{s.get('gpu_mem', 0) or 0:.0f} / {s.get('gpu_mem_total', 0) or 0:.0f} MB"
    gp = f"{s.get('gpu_power') or 0:.1f} W, {s.get('gpu_clock') or 0:.0f} MHz"
    t.add_row("GPU  RTX 2050", color_temp(s.get("gpu_temp")), bar(s.get("gpu_util")), f"{gm} | {gp}")
    t.add_row("CPU  Ryzen", color_temp(s.get("cpu_temp"), 80, 92), bar(s.get("cpu_util"), style="blue"),
              f"{s.get('cpu_freq') or 0:.0f} MHz, {psutil.cpu_count()} oqim")
    t.add_row("iGPU AMD", color_temp(s.get("igpu_temp")), Text(""), "")
    t.add_row("SSD  NVMe", color_temp(s.get("ssd_temp"), 65, 75), Text(""), "")
    ram_pct = s["ram_used"] / s["ram_total"] * 100
    t.add_row("RAM", Text(""), bar(ram_pct, style="magenta"), f"{s['ram_used']:.1f} / {s['ram_total']:.1f} GB")

    f1, f2 = s.get("fan1"), s.get("fan2")
    fans = f"Fan 1: {f1:.0f} rpm   Fan 2: {f2:.0f} rpm" if f1 is not None else "Fan: –"
    pw = ("Zaryadga ulangan ⚡" if s.get("plugged") else "[bold red]Batareyada! (GPU sekinlashadi)[/]")
    thr = s.get("gpu_throttle", "")
    thr_txt = "" if thr in ("", "0x0000000000000000", "0x0000000000000001") else f"   GPU cheklov kodi: {thr}"
    info = Text.from_markup(
        f"{fans}\n{pw}  Batareya: {s.get('battery') or 0:.0f}%{thr_txt}\n"
        f"Maksimum: GPU {peak['gpu']:.0f} °C, CPU {peak['cpu']:.0f} °C"
    )

    tail = ""
    if TRAIN_LOG.exists():
        lines = TRAIN_LOG.read_text(encoding="utf-8").splitlines()[-8:]
        tail = "\n".join(l[:140] for l in lines)
    return Group(
        Panel(t, title=f"[bold]Kompyuter holati[/]  {datetime.now():%H:%M:%S}", border_style="cyan"),
        Panel(info, border_style="green"),
        Panel(Text(tail or "O‘qitish hali boshlanmagan"), title="O‘qitish jurnali (oxirgi satrlar)",
              border_style="yellow"),
    )


def main():
    LOG_CSV.parent.mkdir(exist_ok=True)
    new = not LOG_CSV.exists()
    f = open(LOG_CSV, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        w.writeheader()
    psutil.cpu_percent(interval=None)
    peak = {"gpu": 0, "cpu": 0}
    with Live(refresh_per_second=1, screen=True) as live:
        try:
            while True:
                s = hw.snapshot()
                peak["gpu"] = max(peak["gpu"], s.get("gpu_temp") or 0)
                peak["cpu"] = max(peak["cpu"], s.get("cpu_temp") or 0)
                w.writerow({"time": datetime.now().isoformat(timespec="seconds"), **s})
                f.flush()
                live.update(render(s, peak))
                time.sleep(2)
        except KeyboardInterrupt:
            pass
    f.close()


if __name__ == "__main__":
    main()
