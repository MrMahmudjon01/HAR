# Smartfon sensorlari asosida inson harakatini tanish: CNN, LSTM va CNN-LSTM

UCI HAR ma’lumotida uchta arxitektura aniqlik, tezlik va resurs sarfi bo‘yicha solishtiriladi.
Modellar xom signaldan (9 kanal × 128 qadam) o‘qiydi, tayyor 561 belgili fayl ishlatilmaydi.

## Ishga tushirish

```bash
cd har_project
../.venv/bin/python run_all.py            # hamma tajribalar + grafiklar (~10 daqiqa)
../.venv/bin/python run_all.py --part main  # faqat asosiy 9 ta o‘qitish
../.venv/bin/python monitor.py            # boshqa terminalda: harorat, fan, yuklama
```

`run_all.py` to‘xtab qolsa, qayta ishga tushiring: tugagan o‘qitishlar o‘tkazib yuboriladi.
Hammasini boshidan o‘qitish uchun `results/` va `checkpoints/` papkalarini o‘chiring.

## Tuzilish

| Fayl | Vazifasi |
|---|---|
| `src/data.py` | Yuklash, kishilar bo‘yicha validatsiya (7, 17, 23, 28), train bo‘yicha normalizatsiya |
| `src/models.py` | CNN (49 478), LSTM (52 870), CNN-LSTM (57 414), GRU (39 750 parametr) |
| `src/train.py` | Adam 1e-3, batch 64, ≤50 epoxa, early stopping 8, ReduceLROnPlateau, clipping 1,0 |
| `src/evaluate.py` | Aniqlik, macro F1, xatoliklar matritsasi, inferens vaqti |
| `src/plots.py` | `results/figures/` dagi barcha grafiklar |
| `src/hw.py` | GPU/CPU harorati, fanlar, yuklama |
| `monitor.py` | Jonli monitoring oynasi, `results/monitor_log.csv` ga yozadi |
| `notebooks/01_eda.ipynb` | Ma’lumotni o‘rganish |

## Telefonda sinash (Android, Wi-Fi orqali debugging)

1. Telefonda: **Sozlamalar → Telefon haqida → Build raqami** ustiga 7 marta bosing (dasturchi rejimi).
2. **Dasturchi parametrlari → Wi-Fi orqali debugging (Wireless debugging)** ni yoqing. Telefon va noutbuk bitta Wi-Fi’da bo‘lsin.
3. Birinchi marta: **“Kod orqali qurilmani ulash”** → noutbukda `adb pair <IP>:<PORT> <6 xonali kod>`.
4. Ulanish: `adb connect <IP>:<PORT>` (Wireless debugging oynasidagi asosiy port, pairing portidan farq qiladi).
5. `../.venv/bin/python phone_server.py` → `adb reverse` o‘zi sozlanadi, telefonda sahifa ochiladi.
6. Telefonda **Boshlash** → telefonni belga vertikal, ekrani oldinga qaratib qo‘ying → **Kalibrlash** (5 s tik turing).
7. Natija telefonda ham, noutbuk terminalida ham ko‘rinadi.

### Doimiy ishlash: HAR sensor ilovasi (tavsiya etiladi)

Brauzer sahifasi yopilganda yoki ekran o‘chganda Chrome sensorlarni to‘xtatadi. `android/` dagi kichik ilova
fonda xizmat (foreground service) sifatida ishlaydi: ilova yopilsa ham, ekran o‘chsa ham ma’lumot yuboradi,
hozirgi harakat bildirishnomada ko‘rinadi. Format brauzer bilan bir xil, server o‘zgarmaydi.

```bash
android/build.sh install      # Gradle’siz yig‘ish (SDK build-tools + JetBrains JDK) va telefonga o‘rnatish
adb shell am start -n uz.har.sensor/.MainActivity --es action start   # noutbukdan boshlash (ixtiyoriy)
```

Ilovada: **Boshlash** → **Kalibrlash** (5 s tik turing). **Batareya cheklovini o‘chirish** tugmasini bir marta bosing,
aks holda Samsung uzoq vaqtdan keyin xizmatni to‘xtatishi mumkin. Server bir vaqtda faqat bitta manbani
(ilova yoki brauzer) qabul qiladi.

### Ulanish avtomatik (`src/phone_link.py`)

Server har 3 s da telefonni qidiradi: USB → eslab qolingan IP:5555 → mDNS → tarmoq skaneri, keyin `adb reverse`.
USB ulangan har safar `adb tcpip 5555` yoqiladi va IP `~/.config/har_phone.json` ga yoziladi.
Telefon qayta yoqilsa, USB’ni bir marta ulash kifoya. **Telefon 5 GHz Wi-Fi tarmog‘ida bo‘lsin**: 2,4 GHz tarmoqda
router simsiz qurilmalarni bir-biridan ajratadi.

Telefondagi testni baholash: sahifada harakatni tanlab **Yozib olish** (har biriga 30–60 s), keyin:

```bash
../.venv/bin/python predict.py recordings/*.csv
```

Tekshiruvlar: `predict.py --uci-test` (normalizatsiya fayli o‘qitishdagi natijani aynan takrorlaydi),
`predict.py --selftest` (UCI signali telefon ko‘rinishiga o‘tkazilib, telefon zanjiridan o‘tkaziladi: 91,1%).

| Fayl | Vazifasi |
|---|---|
| `checkpoints/norm_stats.json` | 9 kanalning o‘rtachasi va og‘ishi (faqat train kishilaridan) |
| `src/deploy.py` | `Predictor`: checkpoint + normalizatsiya, bitta model yoki 9 ta checkpoint ansambli |
| `src/phone.py` | Telefon signali → UCI: 50 Hz, median + 20 Hz filtr, gravitatsiya 0,3 Hz, g va rad/s, kalibrlash |
| `phone_server.py` | Telefon bilan aloqa, jonli tanish, yozib olish |
| `static/phone.html` | Telefonda ochiladigan sahifa |
| `predict.py` | Yozuvlarni baholash va tekshiruvlar |

## Natija fayllari

- `results/summary.csv`: asosiy taqqoslash jadvali (3 seed o‘rtachasi ± og‘ish)
- `results/runs.csv`: har bir o‘qitish bo‘yicha batafsil natija
- `results/inference.csv`, `results/noise.csv`: inferens vaqti, shovqin tajribasi
- `results/figures/*.png`: 11 ta grafik
- `results/train_log.txt`: to‘liq o‘qitish jurnali
- `checkpoints/*.pt`: saqlangan modellar

## Rejadan farqlar

- Linux (Ubuntu), Python 3.12, PyTorch 2.14 + CUDA ishlatilgan; Windows’ga oid qadamlar kerak bo‘lmadi.
- Ma’lumot butunlay GPU xotirasida turadi (`GpuLoader`), shuning uchun `DataLoader` ishlatilmagan: bu tezroq.
- Hamma modellar kirishni `(batch, 128, C)` shaklida oladi, CNN qismlari uni o‘zi `(batch, C, 128)` ga o‘giradi.
- `cudnn.benchmark` o‘chirilgan: u ~3 GB vaqtinchalik xotira olib, GPU xotirasi o‘lchovini buzadi.
- CPU inferens vaqti 1 oqimda o‘lchanadi (telefondagi sharoitga yaqin).
- Qo‘shimcha tajribalar: GRU, faqat akselerometr (6 kanal), shovqin (σ = 0–1), train’ning 25/50/100% qismi.
