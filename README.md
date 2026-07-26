# 🔍 Defect Detection — обнаружение дефектов на поверхности деталей

Портфолио-проект по **компьютерному зрению для контроля качества (QC / AOI)** на производстве.

Система автоматически находит **царапины, трещины, пятна, вмятины** и другие дефекты поверхности по фотографии детали — без обязательного GPU и тяжёлого deep learning.

> Трек: *Цифровые технологии в промышленности* · classical CV pipeline (Sobel · Canny · Contours)

---

## 🎯 Какую задачу решает

На металлургических, машиностроительных и сборочных линиях **ручная визуальная инспекция**:

- медленная и субъективная;
- зависит от усталости оператора;
- плохо масштабируется на 100% контроль.

**Defect Detection** автоматизирует первичный осмотр кадра:

1. Принимает фото поверхности (камера / микроскоп / AOI).
2. Предобрабатывает изображение (шум, неравномерный свет).
3. Выделяет границы (Sobel / Canny / Laplacian).
4. Находит контуры и отфильтровывает дефекты по геометрии.
5. Показывает оператору **размеченный кадр + KPI** (число дефектов, площадь, %).

**Бизнес-ценность:** снижение брака, меньше пропусков критичных дефектов, единый стандарт инспекции, данные для прослеживаемости партии.

---

## 🛠️ Методы

| Этап | Метод | Зачем в промышленности |
|------|--------|------------------------|
| Grayscale | `cvtColor` | Дефекты поверхности чаще видны по яркости |
| Denoise | Gaussian / Bilateral | Шум камеры, вибрация, пыль на оптике |
| Контраст | **CLAHE** | Неравномерное освещение линии |
| Границы | **Sobel**, **Canny**, Laplacian, Combined | Царапины / трещины / пятна |
| Сегментация | Contours + morphology close | Связные области дефектов |
| Классификация | Эвристики: area, perimeter, compactness, aspect | Быстрый interpretable QC без GPU |

Опционально датасет можно заменить на **NEU Surface Defect** / **Magnetic Tile** — достаточно положить файлы в `data/raw/`.

---

## 📁 Структура проекта

```text
Defect Detection/
├── data/
│   ├── raw/                 # ваши изображения
│   ├── processed/           # результаты пайплайна
│   └── sample/              # демо-кадры (синтетика металла)
├── notebooks/
│   └── 01_defect_detection_pipeline.ipynb
├── src/
│   ├── preprocessing.py
│   ├── detection.py
│   ├── visualization.py
│   └── utils.py
├── app/
│   └── streamlit_app.py
├── scripts/
│   └── generate_samples.py
├── models/
├── reports/figures/
├── run_pipeline.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 Установка и запуск

### 1. Окружение

```bash
cd "Defect Detection"
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Данные

**Вариант А — демо (синтетика «металла»):**

```bash
python scripts/generate_samples.py
```

**Вариант Б — свои / NEU / Magnetic Tile:**

Положите `.jpg` / `.png` в:

```text
data/raw/
```

Система подхватит их автоматически (если `raw` пуст — возьмёт `data/sample/`).

### 3. CLI-пайплайн

```bash
python run_pipeline.py
python run_pipeline.py --method canny --min-area 100
```

Результаты:

- `data/processed/*_annotated.png`
- `reports/figures/*_pipeline.png`
- `reports/detection_report.json`

### 4. Streamlit-дашборд

```bash
streamlit run app/streamlit_app.py
```

Возможности UI:

- drag & drop изображения;
- настройка blur / Canny / min area / метода;
- KPI: число дефектов, площадь, %;
- сравнение Sobel vs Canny vs Laplacian;
- скачивание размеченного PNG.

### 5. Ноутбук

```bash
jupyter notebook notebooks/01_defect_detection_pipeline.ipynb
```

---

## 📊 Примеры результатов

> После `python run_pipeline.py` вставьте скриншоты:

| | |
|--|--|
| Исходник + разметка | `reports/figures/screenshot_result.png` |
| Сравнение методов границ | `reports/figures/edge_methods_comparison.png` |
| Streamlit UI | `reports/figures/screenshot_streamlit.png` |

Типичный отчёт по sample (порядок величин):

| Кадр | Дефектов | Доля площади |
|------|----------|--------------|
| defect_scratch.png | ≥ 1 | зависит от порогов |
| clean_01.png | 0 (при адекватных порогах) | 0% |

Параметры по умолчанию: `combined`, blur=5, Canny 50/150, min_area=80.

---

## 🧠 Почему classical CV, а не сразу YOLO?

Для портфолио и цеха это плюс:

- **интерпретируемость** — инженер видит границы и пороги;
- **нет GPU** — работает на обычном ПК линии;
- **быстрый cold start** — секунды, не часы обучения;
- понятная база, на которую потом сажается **YOLO / сегментация**.

---

## ✨ Возможные улучшения

1. **YOLO / RT-DETR** — детекция 6 классов NEU (crazing, inclusion, patches, pitted, rolled-in scale, scratches).
2. **Семантическая сегментация** (U-Net) — точная маска площади дефекта.
3. **Аномалии без разметки** (PatchCore, PaDiM) — когда брака мало.
4. **Калибровка камеры / освещения** и фиксация FOV.
5. **Интеграция с MES / OPC-UA** — сигнал «стоп линии» при critical defect.
6. **MLOps**: версия порогов, A/B на партии, дашборд брака по сменам.

---

## 👥 Для кого проект

- студенты трека **«Цифровые технологии в промышленности»**;
- инженеры QC / AOI, желающие прототип без MLOps-монстра;
- портфолио к стажировке / магистратуре (ИТМО и др.).

---

## 📄 Лицензия

Учебный / портфолио-проект. Датасеты третьих сторон — по их лицензиям (NEU, Magnetic Tile и т.д.).

---

```bash
# Быстрый старт
pip install -r requirements.txt
python scripts/generate_samples.py
python run_pipeline.py
streamlit run app/streamlit_app.py
```
