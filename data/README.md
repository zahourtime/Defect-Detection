# Данные

| Папка | Назначение |
|-------|------------|
| `raw/` | Ваши / промышленные изображения (NEU, Magnetic Tile, съёмка с линии) |
| `sample/` | Демо-кадры (синтетическая металлическая поверхность) |
| `processed/` | Выход пайплайна (annotated, edges, preprocessed) |

## Как добавить свои данные

1. Скопируйте `.png` / `.jpg` в `raw/`.
2. Запустите: `python run_pipeline.py` или Streamlit.

## Демо без внешнего датасета

```bash
python scripts/generate_samples.py
```

## NEU Surface Defect / Magnetic Tile

Скачайте датасет с официального источника и распакуйте изображения в `data/raw/`
(можно с подпапками — при необходимости используйте `list_images(..., recursive=True)`).
