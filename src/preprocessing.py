"""
Предобработка изображений для промышленного контроля качества.

Этапы (типичный цех / линия AOI):
1. Перевод в grayscale — дефекты поверхности чаще видны по яркости.
2. Подавление шума — Gaussian / bilateral (сохраняет края).
3. Выравнивание контраста — CLAHE (локальная адаптация к освещению).
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple

import cv2
import numpy as np

from src.utils import ensure_odd, logger


DenoiseMethod = Literal["gaussian", "bilateral", "none"]


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Переводит изображение в оттенки серого.

    Args:
        image: BGR / RGB / уже grayscale.

    Returns:
        np.ndarray: одноканальное изображение uint8.
    """
    if image is None or image.size == 0:
        raise ValueError("Пустое изображение передано в to_grayscale")
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 3:
        # OpenCV ожидает BGR; если уже RGB — результат близок, для pipeline достаточно
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Неподдерживаемая форма изображения: {image.shape}")


def denoise(
    gray: np.ndarray,
    method: DenoiseMethod = "gaussian",
    blur_ksize: int = 5,
    bilateral_d: int = 9,
    bilateral_sigma_color: float = 75.0,
    bilateral_sigma_space: float = 75.0,
) -> np.ndarray:
    """
    Удаляет шум с поверхности (камера, вибрация, пыль на оптике).

    Args:
        gray: grayscale-изображение.
        method: 'gaussian' | 'bilateral' | 'none'.
        blur_ksize: размер ядра Gaussian (нечётный).
        bilateral_d: диаметр окрестности bilateral.
        bilateral_sigma_color: sigma по цвету/яркости.
        bilateral_sigma_space: sigma по координатам.

    Returns:
        np.ndarray: сглаженное grayscale-изображение.
    """
    if method == "none":
        return gray.copy()
    if method == "gaussian":
        k = ensure_odd(blur_ksize, minimum=3)
        return cv2.GaussianBlur(gray, (k, k), 0)
    if method == "bilateral":
        return cv2.bilateralFilter(
            gray,
            d=int(bilateral_d),
            sigmaColor=float(bilateral_sigma_color),
            sigmaSpace=float(bilateral_sigma_space),
        )
    raise ValueError(f"Неизвестный метод denoising: {method}")


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Локальное выравнивание гистограммы (CLAHE).

    В промышленности освещение на линии часто неравномерное
    (блики, тени от оснастки). CLAHE повышает контраст локально,
    не «выжигая» всю поверхность.

    Args:
        gray: grayscale.
        clip_limit: порог ограничения контраста.
        tile_grid_size: размер сетки тайлов.

    Returns:
        np.ndarray: изображение после CLAHE.
    """
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=tile_grid_size,
    )
    return clahe.apply(gray)


def preprocess(
    image: np.ndarray,
    denoise_method: DenoiseMethod = "gaussian",
    blur_ksize: int = 5,
    use_clahe: bool = True,
    clahe_clip: float = 2.0,
    clahe_grid: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Полная предобработка: grayscale → denoise → CLAHE.

    Args:
        image: исходное BGR/grayscale.
        denoise_method: метод шумоподавления.
        blur_ksize: размер Gaussian-ядра.
        use_clahe: применять ли CLAHE.
        clahe_clip: clipLimit CLAHE.
        clahe_grid: размер тайлов CLAHE.

    Returns:
        np.ndarray: подготовленное grayscale-изображение.
    """
    gray = to_grayscale(image)
    cleaned = denoise(gray, method=denoise_method, blur_ksize=blur_ksize)
    if use_clahe:
        cleaned = apply_clahe(cleaned, clip_limit=clahe_clip, tile_grid_size=clahe_grid)
    logger.debug(
        "Предобработка: denoise=%s, clahe=%s, shape=%s",
        denoise_method,
        use_clahe,
        cleaned.shape,
    )
    return cleaned


def preprocess_steps(
    image: np.ndarray,
    denoise_method: DenoiseMethod = "gaussian",
    blur_ksize: int = 5,
    clahe_clip: float = 2.0,
) -> dict:
    """
    Возвращает промежуточные этапы предобработки (для ноутбука / UI).

    Returns:
        dict с ключами: original_gray, denoised, clahe.
    """
    gray = to_grayscale(image)
    denoised = denoise(gray, method=denoise_method, blur_ksize=blur_ksize)
    clahe = apply_clahe(denoised, clip_limit=clahe_clip)
    return {
        "original_gray": gray,
        "denoised": denoised,
        "clahe": clahe,
    }
