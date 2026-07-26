"""
Генерация синтетических изображений металлической поверхности с дефектами.

Используется, когда нет доступа к NEU-DET / Magnetic Tile.
Картинки кладутся в data/sample/ для демо и быстрых тестов.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import get_data_dir, save_image


def metal_background(h: int = 400, w: int = 500, seed: int = 0) -> np.ndarray:
    """Генерирует текстуру «металлической» поверхности."""
    rng = np.random.default_rng(seed)
    base = rng.normal(140, 18, size=(h, w)).astype(np.float32)
    # лёгкие полосы проката
    for i in range(0, h, 7):
        base[i : i + 2, :] += rng.normal(0, 8)
    noise = rng.normal(0, 6, size=(h, w))
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def add_scratch(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Длинная царапина."""
    out = img.copy()
    h, w = out.shape[:2]
    x1, y1 = int(rng.integers(20, w // 3)), int(rng.integers(20, h - 20))
    x2, y2 = int(rng.integers(2 * w // 3, w - 20)), int(rng.integers(20, h - 20))
    thickness = int(rng.integers(1, 3))
    cv2.line(out, (x1, y1), (x2, y2), (30, 30, 30), thickness, cv2.LINE_AA)
    # лёгкое размытие края
    return out


def add_crack(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ломаная трещина."""
    out = img.copy()
    h, w = out.shape[:2]
    n = int(rng.integers(4, 8))
    pts = np.column_stack(
        [
            rng.integers(30, w - 30, size=n),
            rng.integers(30, h - 30, size=n),
        ]
    ).astype(np.int32)
    # сортировка по x для «трещины»
    pts = pts[np.argsort(pts[:, 0])]
    cv2.polylines(out, [pts], False, (20, 20, 20), 1, cv2.LINE_AA)
    return out


def add_spot(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Пятно / inclusion."""
    out = img.copy()
    h, w = out.shape[:2]
    cx, cy = int(rng.integers(40, w - 40)), int(rng.integers(40, h - 40))
    axes = (int(rng.integers(8, 25)), int(rng.integers(6, 20)))
    angle = float(rng.integers(0, 180))
    color = int(rng.integers(15, 55))
    cv2.ellipse(out, (cx, cy), axes, angle, 0, 360, (color, color, color), -1)
    return out


def add_dent(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Вмятина — градиентное пятно."""
    out = img.astype(np.float32)
    h, w = out.shape[:2]
    cx, cy = int(rng.integers(50, w - 50)), int(rng.integers(50, h - 50))
    radius = int(rng.integers(15, 35))
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    mask = dist <= radius
    falloff = 1.0 - (dist / radius)
    falloff = np.clip(falloff, 0, 1) ** 1.5
    for c in range(3):
        channel = out[:, :, c]
        channel[mask] = channel[mask] - 50 * falloff[mask]
        out[:, :, c] = channel
    return np.clip(out, 0, 255).astype(np.uint8)


def generate_all(n_clean: int = 2, n_defect: int = 6) -> list[Path]:
    """Генерирует набор sample-изображений."""
    out_dir = get_data_dir("sample")
    paths: list[Path] = []
    rng = np.random.default_rng(42)

    for i in range(n_clean):
        img = metal_background(seed=10 + i)
        p = out_dir / f"clean_{i + 1:02d}.png"
        save_image(p, img)
        paths.append(p)

    makers = [
        ("scratch", add_scratch),
        ("crack", add_crack),
        ("spot", add_spot),
        ("dent", add_dent),
        ("mixed", None),
        ("scratch2", add_scratch),
    ]

    for i, (name, fn) in enumerate(makers[:n_defect]):
        img = metal_background(seed=100 + i)
        if name == "mixed":
            img = add_scratch(img, rng)
            img = add_spot(img, rng)
            img = add_crack(img, rng)
        else:
            assert fn is not None
            img = fn(img, rng)
            if rng.random() > 0.5:
                img = add_spot(img, rng)
        p = out_dir / f"defect_{name}.png"
        save_image(p, img)
        paths.append(p)

    # Копия в raw для «реального» сценария
    raw = get_data_dir("raw")
    for p in paths[:4]:
        target = raw / p.name
        if not target.exists():
            save_image(target, cv2.imread(str(p)))

    print(f"Сгенерировано {len(paths)} изображений → {out_dir}")
    return paths


if __name__ == "__main__":
    generate_all()
