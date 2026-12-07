# Harakat: telefon sensorlari bilan harakatni tanish

**Smartphone Human Activity Recognition (HAR):** CNN vs LSTM vs CNN-LSTM comparison on UCI HAR, a model trained on 4 datasets (UCI HAR, MotionSense, WISDM, HHAR), and an Android app that runs the model on-device. Documentation is in Uzbek.

Telefon akselerometri va giroskopidan foydalanib, odam nima qilayotganini aniqlaydigan loyiha:
**yurish, yugurish, zinadan chiqish, zinadan tushish, o‘tirish, turish, yotish va velosiped**.

Loyiha ikki qismdan iborat:

1. **Tadqiqot:** uchta neyron tarmoq (CNN, LSTM, CNN-LSTM) bir xil sharoitda solishtirildi.
2. **Android ilova "Harakat":** o‘qitilgan model telefonning o‘zida ishlaydi. Internet ham, kompyuter ham kerak emas, ma’lumot telefondan chiqmaydi.

<p align="center"><img src="results/figures/04_xatoliklar_matritsasi.png" width="640"></p>

## Ilovani o‘rnatish

1. [Releases](../../releases) bo‘limidan `har-sensor.apk` faylini yuklab oling va telefonga o‘rnating (Android 8+).
2. Ilovani oching va **Boshlash** tugmasini bosing.
3. Telefonni odatda qayerda olib yursangiz, o‘sha joyga qo‘ying (cho‘ntak, bel), tik turing va **Kalibrlash** tugmasini bosing (5 soniya).
4. Shu bilan tayyor: ilova fonda ishlaydi, ekran o‘chiq bo‘lsa ham harakatni kuzatadi.

Ilova bugungi kunni ko‘rsatadi: qancha yurdingiz, o‘tirdingiz, yotdingiz, soatlar va kun qismlari bo‘yicha taqsimot, vaqt chizig‘i va qisqa xulosa.

**Model adashsa,** "O‘rgatish" bo‘limida harakatni tanlang va **Yozib olish** tugmasini bosing. 60 soniya o‘sha holatda turing: ilova sizning namunalaringizni eslab qoladi va keyin sizni yaxshiroq taniydi.

## Natijalar

### 1. Uchta model taqqoslandi (UCI HAR, 6 ta harakat)

| Model | Parametr | Test aniqligi | Macro F1 | CPU inferens |
|---|---|---|---|---|
| **CNN** | 49 478 | **91,3 ± 0,7%** | 0,914 | **0,22 ms** |
| LSTM | 52 870 | 89,2 ± 1,3% | 0,892 | 0,54 ms |
| CNN-LSTM | 57 414 | 90,6 ± 1,3% | 0,907 | 0,37 ms |

Natijalar 3 ta seed bo‘yicha o‘rtacha. Hamma modellar uchun bir xil sharoit: bir xil ma’lumot, bir xil bo‘linish, ~50 ming parametr. Eng yaxshi tanlov CNN bo‘ldi: u eng aniq va eng tez.

### 2. Telefon uchun yangi model (4 ta dataset, 8 ta harakat)

Faqat UCI'da o‘qitilgan model boshqa telefonlarda yomon ishlaydi. Shuning uchun model 4 ta datasetda qayta o‘qitildi: 110 728 oyna, 114 kishi. Test o‘qitishda qatnashmagan odamlarda o‘tkazildi:

| Test | Eski model (faqat UCI) | Yangi model |
|---|---|---|
| Boshqa odamlar va telefonlar | 45,5% | **95,1%** |
| Hammasi, 8 ta harakat | 44,4% | **93,8%** |

Telefondagi model: CNN, 49 ming parametr, 193 KB. Bitta oyna (2,56 soniyalik signal) telefonda ~25 ms da hisoblanadi.

## Loyihani kompyuterda ishga tushirish

```bash
git clone https://github.com/MrMahmudjon01/smartphone-human-activity-recognition.git
cd smartphone-human-activity-recognition
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

O‘qitilgan modellar repoda bor (`checkpoints/`, `android/res/raw/har_model.bin`), ularni ishlatish uchun qayta o‘qitish shart emas.

Modellarni o‘zingiz qayta o‘qitmoqchi bo‘lsangiz:

```bash
bash scripts/download_data.sh   # datasetlarni yuklab olish (~1,3 GB)
python run_all.py               # 1-tadqiqot: CNN / LSTM / CNN-LSTM taqqoslash va grafiklar
python train_v3.py              # 2-qism: 4 datasetda telefon modeli
python export_mobile.py         # modelni ilova uchun eksport qilish
cd android && ./build.sh        # APK yig'ish (Android SDK va JDK kerak)
```

## Papkalar

| Papka / fayl | Nima bor |
|---|---|
| `src/` | Ma’lumot, modellar, o‘qitish, baholash, telefon signaliga ishlov berish |
| `run_all.py` | Asosiy taqqoslash tajribasi |
| `train_v3.py`, `src/datasets_extra.py` | Bir nechta datasetda telefon modelini o‘qitish |
| `export_mobile.py` | Modelni telefon uchun binar faylga yozish |
| `android/` | "Harakat" ilovasi (Java, kutubxonasiz) |
| `checkpoints/` | O‘qitilgan modellar |
| `results/` | Natija jadvallari va grafiklar |
| `notebooks/01_eda.ipynb` | Ma’lumotni o‘rganish |
| `docs/TEXNIK.md` | Batafsil texnik tavsif |

## Qanday ishlaydi (qisqacha)

1. Telefon sensorlari soniyasiga ~50 marta o‘lchov beradi.
2. Signal 2,56 soniyalik bo‘laklarga (oynalarga) bo‘linadi va filtrlanadi. Gravitatsiya alohida ajratiladi.
3. CNN har bir oynaga qarab, uning qaysi harakatga tegishli ekanini aytadi.
4. Natijalar kun davomida yig‘ilib, statistikaga aylanadi.

## Foydalanilgan datasetlar

Datasetlar repoga kiritilmagan, ularni `scripts/download_data.sh` yuklab oladi.

- **UCI HAR**: Anguita va boshq., 2013. [Havola](https://archive.ics.uci.edu/dataset/240) (CC BY 4.0)
- **MotionSense**: Malekzadeh va boshq., 2019. [Havola](https://github.com/mmalekzadeh/motion-sense)
- **WISDM 2019**: Weiss, 2019. [Havola](https://archive.ics.uci.edu/dataset/507) (CC BY 4.0)
- **HHAR**: Stisen va boshq., 2015. [Havola](https://archive.ics.uci.edu/dataset/344) (CC BY 4.0)

## Cheklovlar

- "Yotish" faqat bitta datasetda bor, shuning uchun u boshqa harakatlarga qaraganda kamroq aniq. Bu holda "O‘rgatish" funksiyasi yordam beradi.
- Telefon shim cho‘ntagida bo‘lsa, chalqancha yotishni o‘tirishdan ajratish qiyin: ikkala holatda ham son bir xil turadi.
- Telefon stolda yotgan holatni model hozircha alohida tanimaydi.

## Litsenziya

[MIT](LICENSE): bemalol foydalaning, o‘zgartiring va tarqating.
