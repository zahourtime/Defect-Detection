"""
Вспомогательные утилиты проекта Defect Detection.

Содержит:
- пути к директориям (pathlib, без хардкода);
- загрузку изображений и списков файлов;
- проверку существования данных;
- логирование.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Пути
# ---------------------------------------------------------------------------

def get_project_root() -> Path:
    """
    Возвращает корневую директорию проекта Defect Detection.

    Returns:
        Path: абсолютный путь к корню проекта.
    """
    return Path(__file__).resolve().parent.parent


def get_data_dir(subdir: str = "raw") -> Path:
    """
    Возвращает путь к подпапке data/.

    Args:
        subdir: 'raw' | 'processed' | 'sample'.

    Returns:
        Path: путь к директории данных.
    """
    path = get_project_root() / "data" / subdir
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_figures_dir() -> Path:
    """Возвращает reports/figures/ (создаёт при необходимости)."""
    path = get_project_root() / "reports" / "figures"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_dir() -> Path:
    """Возвращает models/."""
    path = get_project_root() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """
    Настраивает логгер проекта.

    Args:
        level: уровень логирования.

    Returns:
        logging.Logger: настроенный логгер.
    """
    logger = logging.getLogger("defect_detection")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "[%(asctime)s] %(levelname)s — %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = setup_logging()


# ---------------------------------------------------------------------------
# Загрузка изображений
# ---------------------------------------------------------------------------

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def is_image_file(path: Union[str, Path]) -> bool:
    """Проверяет, является ли файл изображением по расширению."""
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def list_images(
    directory: Optional[Union[str, Path]] = None,
    recursive: bool = False,
) -> List[Path]:
    """
    Собирает список изображений в директории.

    Если directory не задан — ищет в data/raw, при пустоте — data/sample.

    Args:
        directory: папка с изображениями.
        recursive: искать во вложенных папках.

    Returns:
        List[Path]: отсортированный список путей.

    Raises:
        FileNotFoundError: если папка не существует.
        ValueError: если изображений нет.
    """
    if directory is None:
        raw = get_data_dir("raw")
        paths = list_images(raw, recursive=recursive) if any(raw.iterdir()) else []
        if paths:
            return paths
        sample = get_data_dir("sample")
        logger.info(
            "data/raw/ пуста — используем демонстрационные изображения из data/sample/"
        )
        return list_images(sample, recursive=recursive)

    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(
            f"Папка не найдена: {directory}\n"
            "Положите изображения в data/raw/ или data/sample/."
        )

    pattern_iter: Iterable[Path]
    if recursive:
        pattern_iter = directory.rglob("*")
    else:
        pattern_iter = directory.iterdir()

    images = sorted(
        [p for p in pattern_iter if p.is_file() and is_image_file(p)]
    )
    if not images:
        raise ValueError(
            f"В папке нет изображений: {directory}\n"
            f"Поддерживаемые форматы: {', '.join(sorted(IMAGE_EXTENSIONS))}"
        )
    return images


def load_image(
    path: Union[str, Path],
    color: bool = True,
) -> np.ndarray:
    """
    Загружает изображение через OpenCV (BGR).

    Args:
        path: путь к файлу.
        color: True — цветное (BGR), False — grayscale.

    Returns:
        np.ndarray: изображение.

    Raises:
        FileNotFoundError: файл не существует.
        ValueError: файл не читается как изображение.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Изображение не найдено: {path}")

    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    # Поддержка путей с Unicode (важно на macOS / кириллица)
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, flag)
    if image is None:
        raise ValueError(
            f"Не удалось прочитать изображение: {path}\n"
            "Проверьте формат файла и целостность данных."
        )
    return image


def load_image_rgb(path: Union[str, Path]) -> np.ndarray:
    """Загружает изображение и конвертирует BGR → RGB."""
    bgr = load_image(path, color=True)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_image(path: Union[str, Path], image: np.ndarray) -> Path:
    """
    Сохраняет изображение (поддержка Unicode-путей).

    Args:
        path: путь сохранения.
        image: массив BGR или grayscale.

    Returns:
        Path: путь к сохранённому файлу.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"Не удалось закодировать изображение: {path}")
    buf.tofile(str(path))
    return path


def ensure_odd(value: int, minimum: int = 3) -> int:
    """Гарантирует нечётное положительное значение (для ядер OpenCV)."""
    value = max(int(value), minimum)
    if value % 2 == 0:
        value += 1
    return value


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Конвертирует BGR → RGB; grayscale оставляет как есть."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Нормализует массив в uint8 [0, 255]."""
    if image.dtype == np.uint8:
        return image
    img = image.astype(np.float64)
    mn, mx = img.min(), img.max()
    if mx - mn < 1e-9:
        return np.zeros_like(img, dtype=np.uint8)
    norm = (img - mn) / (mx - mn) * 255.0
    return norm.astype(np.uint8)
