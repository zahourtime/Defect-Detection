"""
Визуализация результатов инспекции дефектов.

Промышленный UI-контекст: оператор линии должен быстро видеть
оригинал, границы и итоговые bounding box'ы с подписями.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.detection import Defect, DetectionResult
from src.utils import bgr_to_rgb, get_figures_dir, to_uint8


# Цвета BGR для отрисовки (индустриальная палитра)
COLOR_BOX = (0, 80, 255)       # оранжево-красный
COLOR_LABEL_BG = (0, 60, 200)
COLOR_TEXT = (255, 255, 255)
COLOR_OK = (80, 200, 80)


def draw_defects(
    image: np.ndarray,
    defects: Sequence[Defect],
    thickness: int = 2,
    show_labels: bool = True,
    show_ids: bool = True,
) -> np.ndarray:
    """
    Рисует bounding box'ы и подписи дефектов на копии изображения.

    Args:
        image: исходное BGR или grayscale.
        defects: список дефектов.
        thickness: толщина рамки.
        show_labels: показывать тип дефекта.
        show_ids: показывать номер.

    Returns:
        np.ndarray: BGR-изображение с разметкой.
    """
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = image.copy()

    if not defects:
        # Зелёная плашка «дефекты не обнаружены»
        cv2.rectangle(canvas, (8, 8), (280, 40), COLOR_OK, -1)
        cv2.putText(
            canvas,
            "No defects detected",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        return canvas

    for d in defects:
        x1, y1 = d.x, d.y
        x2, y2 = d.x + d.width, d.y + d.height
        cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_BOX, thickness)

        if show_labels or show_ids:
            parts = []
            if show_ids:
                parts.append(f"#{d.id}")
            if show_labels:
                parts.append(d.label)
            parts.append(f"A={d.area:.0f}")
            text = " ".join(parts)
            (tw, th), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
            )
            ty = max(y1 - 4, th + 4)
            cv2.rectangle(
                canvas,
                (x1, ty - th - 4),
                (x1 + tw + 6, ty + baseline),
                COLOR_LABEL_BG,
                -1,
            )
            cv2.putText(
                canvas,
                text,
                (x1 + 3, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                COLOR_TEXT,
                1,
                cv2.LINE_AA,
            )
    return canvas


def make_overlay(
    image: np.ndarray,
    edges: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Наложение карты границ (красным) на исходник.

    Args:
        image: BGR.
        edges: grayscale/binary edges.
        alpha: доля edges.

    Returns:
        np.ndarray: BGR overlay.
    """
    if image.ndim == 2:
        base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        base = image.copy()
    edge_color = np.zeros_like(base)
    edge_u8 = to_uint8(edges)
    edge_color[:, :, 2] = edge_u8  # red channel in BGR → actually index 2 is red
    # In BGR: channel 2 is red
    mask = edge_u8 > 0
    out = base.copy()
    out[mask] = cv2.addWeighted(base, 1 - alpha, edge_color, alpha, 0)[mask]
    return out


def plot_pipeline_steps(
    original_bgr: np.ndarray,
    result: DetectionResult,
    extra: Optional[Dict[str, np.ndarray]] = None,
    title: str = "Defect Detection Pipeline",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Строит панель: оригинал | preprocessing | edges | результат.

    Args:
        original_bgr: исходное изображение.
        result: DetectionResult.
        extra: доп. карты (например сравнение методов).
        title: заголовок.
        save_path: куда сохранить figure.
        show: вызывать plt.show().

    Returns:
        matplotlib Figure.
    """
    panels: List[Tuple[str, np.ndarray, str]] = []
    panels.append(("1. Original", bgr_to_rgb(original_bgr), "rgb"))
    if result.preprocessed is not None:
        panels.append(("2. Preprocessed (CLAHE)", result.preprocessed, "gray"))
    if result.edges is not None:
        panels.append((f"3. Edges ({result.method})", result.edges, "gray"))
    annotated = draw_defects(original_bgr, result.defects)
    panels.append(
        (
            f"4. Detected: {int(result.stats.get('count', 0))} defects",
            bgr_to_rgb(annotated),
            "rgb",
        )
    )

    if extra:
        for name, img in extra.items():
            kind = "gray" if img.ndim == 2 else "rgb"
            panels.append((name, img if kind == "gray" else bgr_to_rgb(img), kind))

    n = len(panels)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows))
    axes_list = np.atleast_1d(axes).ravel()

    for ax, (name, img, kind) in zip(axes_list, panels):
        if kind == "gray":
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(img)
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.axis("off")
    for ax in axes_list[n:]:
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    stats = result.stats
    fig.text(
        0.5,
        -0.02,
        f"Count={int(stats.get('count', 0))} | "
        f"Area={stats.get('total_area_px', 0):.0f}px "
        f"({stats.get('area_percent', 0):.2f}%)",
        ha="center",
        fontsize=10,
    )
    plt.tight_layout()

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    return fig


def plot_edge_comparison(
    gray: np.ndarray,
    edge_maps: Dict[str, np.ndarray],
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Сравнение методов выделения границ (Sobel / Canny / …).

    Args:
        gray: предобработанный grayscale.
        edge_maps: dict method → edges.
        save_path: путь сохранения.
        show: показать окно.

    Returns:
        Figure.
    """
    items = [("Preprocessed", gray)] + list(edge_maps.items())
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 3.4))
    axes = np.atleast_1d(axes)
    for ax, (name, img) in zip(axes, items):
        ax.imshow(img, cmap="gray")
        ax.set_title(name, fontweight="bold", fontsize=10)
        ax.axis("off")
    fig.suptitle("Сравнение методов выделения границ", fontweight="bold")
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def save_result_images(
    original_bgr: np.ndarray,
    result: DetectionResult,
    stem: str = "result",
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """
    Сохраняет edges и annotated результат на диск.

    Args:
        original_bgr: исходник.
        result: DetectionResult.
        stem: базовое имя файла.
        output_dir: папка (по умолчанию data/processed).

    Returns:
        dict: ключ → Path.
    """
    if output_dir is None:
        from src.utils import get_data_dir

        output_dir = get_data_dir("processed")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {}
    annotated = draw_defects(original_bgr, result.defects)
    p_ann = output_dir / f"{stem}_annotated.png"
    cv2.imwrite(str(p_ann), annotated)
    paths["annotated"] = p_ann

    if result.edges is not None:
        p_e = output_dir / f"{stem}_edges.png"
        cv2.imwrite(str(p_e), result.edges)
        paths["edges"] = p_e

    if result.preprocessed is not None:
        p_p = output_dir / f"{stem}_preprocessed.png"
        cv2.imwrite(str(p_p), result.preprocessed)
        paths["preprocessed"] = p_p

    return paths


def encode_image_png(image_bgr: np.ndarray) -> bytes:
    """Кодирует BGR-изображение в PNG-байты (для Streamlit download)."""
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("Не удалось закодировать PNG")
    return buf.tobytes()
