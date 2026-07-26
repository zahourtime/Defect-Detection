"""
Streamlit-дашборд: промышленное обнаружение дефектов поверхности.

Запуск из корня проекта:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection import (
    compare_edge_methods,
    detect_defects,
    extract_edges,
)
from src.preprocessing import preprocess, preprocess_steps
from src.utils import bgr_to_rgb, list_images, load_image
from src.visualization import draw_defects, encode_image_png

# ---------------------------------------------------------------------------
# Страница и стиль
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Defect Detection | Surface QC",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: linear-gradient(180deg, #0d1117 0%, #161b22 50%, #1a2332 100%);
    }
    h1, h2, h3 { color: #e6edf3 !important; font-weight: 600 !important; }
    p, label, span, li { color: #c9d1d9 !important; }
    section[data-testid="stSidebar"] {
        background: #0d1117;
        border-right: 1px solid #30363d;
    }
    div[data-testid="stMetric"] {
        background: #21262d;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 10px 14px;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #58a6ff !important;
    }
    .info-card {
        background: #21262d;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .status-ok {
        background: rgba(46, 160, 67, 0.15);
        border: 1px solid #2ea043;
        color: #3fb950 !important;
        border-radius: 10px;
        padding: 14px;
        text-align: center;
        font-weight: 600;
    }
    .status-fail {
        background: rgba(248, 81, 73, 0.12);
        border: 1px solid #f85149;
        color: #ff7b72 !important;
        border-radius: 10px;
        padding: 14px;
        text-align: center;
        font-weight: 600;
    }
    .footer {
        color: #8b949e !important;
        font-size: 0.85rem;
        text-align: center;
        margin-top: 2rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    """PIL RGB → OpenCV BGR."""
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_from_uploader(uploaded) -> Optional[np.ndarray]:
    """Читает загруженный файл Streamlit."""
    if uploaded is None:
        return None
    try:
        pil = Image.open(uploaded)
        return pil_to_bgr(pil)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Не удалось открыть изображение: {exc}")
        return None


def sidebar_controls() -> dict:
    """Боковая панель: загрузка и параметры."""
    st.sidebar.title("🔍 Surface QC")
    st.sidebar.caption(
        "Автоматический контроль качества поверхности\n"
        "Классический CV: Sobel · Canny · Contours"
    )
    st.sidebar.markdown("---")

    uploaded = st.sidebar.file_uploader(
        "Загрузить изображение",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
        help="Фото детали с линии / микроскопа / AOI",
    )

    sample_name = None
    try:
        samples = list_images(ROOT / "data" / "sample")
        names = [p.name for p in samples]
        if names:
            st.sidebar.markdown("**Или sample из data/sample/**")
            use_sample = st.sidebar.checkbox("Использовать sample", value=uploaded is None)
            if use_sample:
                sample_name = st.sidebar.selectbox("Sample", names)
            else:
                sample_name = None
        else:
            use_sample = False
    except (FileNotFoundError, ValueError):
        samples = []
        use_sample = False

    st.sidebar.markdown("---")
    st.sidebar.subheader("Параметры пайплайна")

    method = st.sidebar.selectbox(
        "Метод границ",
        options=["combined", "canny", "sobel", "laplacian"],
        index=0,
        help="Combined = Sobel ∪ Canny — рекомендуется для смешанных дефектов",
    )
    blur_ksize = st.sidebar.slider("Размер ядра размытия", 1, 15, 5, 2)
    canny_th1 = st.sidebar.slider("Canny threshold 1", 0, 255, 50, 1)
    canny_th2 = st.sidebar.slider("Canny threshold 2", 0, 255, 150, 1)
    min_area = st.sidebar.slider("Мин. площадь дефекта (px)", 10, 2000, 80, 10)
    denoise = st.sidebar.selectbox("Шумоподавление", ["gaussian", "bilateral", "none"])
    use_clahe = st.sidebar.checkbox("CLAHE (контраст)", value=True)
    show_compare = st.sidebar.checkbox("Сравнить методы границ", value=False)

    return {
        "uploaded": uploaded,
        "sample_name": sample_name if use_sample else None,
        "method": method,
        "blur_ksize": blur_ksize,
        "canny_th1": canny_th1,
        "canny_th2": canny_th2,
        "min_area": float(min_area),
        "denoise": denoise,
        "use_clahe": use_clahe,
        "show_compare": show_compare,
    }


def resolve_image(cfg: dict) -> Tuple[Optional[np.ndarray], str]:
    """Определяет источник кадра."""
    if cfg["uploaded"] is not None:
        img = load_from_uploader(cfg["uploaded"])
        return img, cfg["uploaded"].name
    if cfg["sample_name"]:
        path = ROOT / "data" / "sample" / cfg["sample_name"]
        try:
            return load_image(path), cfg["sample_name"]
        except (FileNotFoundError, ValueError) as exc:
            st.error(str(exc))
            return None, ""
    # fallback: first raw
    try:
        imgs = list_images()
        return load_image(imgs[0]), imgs[0].name
    except (FileNotFoundError, ValueError):
        return None, ""


def main() -> None:
    st.title("🔍 Defect Detection — Surface Quality Control")
    st.markdown(
        """
        <div class="info-card">
        <b>Промышленная задача:</b> автоматическое обнаружение царапин, трещин,
        пятен и вмятин на поверхности деталей. Снижение брака и нагрузки
        на ручную визуальную инспекцию (AOI / visual QC).
        </div>
        """,
        unsafe_allow_html=True,
    )

    cfg = sidebar_controls()
    image, name = resolve_image(cfg)

    if image is None:
        st.warning(
            "Загрузите изображение в боковой панели или положите файлы в "
            "`data/raw/` / `data/sample/`.\n\n"
            "Сгенерировать демо: `python scripts/generate_samples.py`"
        )
        st.markdown(
            """
            <div class="info-card">
            <b>Методы:</b> grayscale → Gaussian/bilateral → CLAHE →
            Sobel / Canny / Laplacian → контуры → эвристики площади и компактности.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Детекция
    with st.spinner("Инспекция поверхности…"):
        result = detect_defects(
            image,
            method=cfg["method"],  # type: ignore[arg-type]
            blur_ksize=cfg["blur_ksize"],
            denoise_method=cfg["denoise"],  # type: ignore[arg-type]
            use_clahe=cfg["use_clahe"],
            canny_th1=cfg["canny_th1"],
            canny_th2=cfg["canny_th2"],
            min_area=cfg["min_area"],
        )
        annotated = draw_defects(image, result.defects)

    # KPI
    count = int(result.stats["count"])
    area_pct = result.stats["area_percent"]
    total_area = result.stats["total_area_px"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Дефектов", f"{count}")
    c2.metric("Площадь дефектов", f"{total_area:.0f} px")
    c3.metric("Доля площади", f"{area_pct:.2f}%")
    c4.metric("Метод", cfg["method"])

    if count == 0:
        st.markdown(
            '<div class="status-ok">✓ Поверхность в норме — дефекты не обнаружены '
            "(при текущих порогах)</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="status-fail">⚠ Обнаружено дефектов: {count}. '
            f"Рекомендуется ручная проверка / отбраковка.</div>",
            unsafe_allow_html=True,
        )

    # Основная визуализация
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Исходное изображение")
        st.image(bgr_to_rgb(image), caption=name, use_container_width=True)
    with col_b:
        st.subheader("Результат инспекции")
        st.image(
            bgr_to_rgb(annotated),
            caption=f"Defects: {count}",
            use_container_width=True,
        )

    # Промежуточные этапы
    with st.expander("Этапы предобработки и границы", expanded=False):
        steps = preprocess_steps(
            image,
            denoise_method=cfg["denoise"],  # type: ignore[arg-type]
            blur_ksize=cfg["blur_ksize"],
        )
        e1, e2, e3, e4 = st.columns(4)
        e1.image(steps["original_gray"], caption="Grayscale", use_container_width=True, clamp=True)
        e2.image(steps["denoised"], caption="Denoised", use_container_width=True, clamp=True)
        e3.image(steps["clahe"], caption="CLAHE", use_container_width=True, clamp=True)
        if result.edges is not None:
            e4.image(result.edges, caption=f"Edges ({cfg['method']})", use_container_width=True, clamp=True)

    if cfg["show_compare"] and result.preprocessed is not None:
        st.subheader("Сравнение методов выделения границ")
        maps = compare_edge_methods(result.preprocessed)
        cols = st.columns(4)
        for col, (mname, emap) in zip(cols, maps.items()):
            col.image(emap, caption=mname, use_container_width=True, clamp=True)

    # Таблица дефектов
    if result.defects:
        st.subheader("Реестр обнаруженных дефектов")
        rows = [
            {
                "ID": d.id,
                "Тип (эвристика)": d.label,
                "X": d.x,
                "Y": d.y,
                "W": d.width,
                "H": d.height,
                "Площадь": round(d.area, 1),
                "Периметр": round(d.perimeter, 1),
                "Компактность": round(d.compactness, 3),
                "Aspect": round(d.aspect_ratio, 2),
            }
            for d in result.defects
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

    # Download
    st.subheader("Экспорт")
    png_bytes = encode_image_png(annotated)
    st.download_button(
        label="⬇️ Скачать результат (PNG)",
        data=png_bytes,
        file_name=f"defect_result_{Path(name).stem}.png",
        mime="image/png",
    )

    st.markdown(
        '<p class="footer">Defect Detection · Computer Vision · '
        "Цифровые технологии в промышленности · QC / AOI</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
