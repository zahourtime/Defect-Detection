"""
Обнаружение дефектов поверхности классическими методами CV.

Пайплайн (без нейросетей — быстрый и интерпретируемый):
1. Выделение границ: Sobel / Canny / Laplacian / комбинированный
2. Поиск контуров
3. Фильтрация по площади, периметру, компактности
4. Классификация «дефект» / «не дефект» эвристиками

Промышленный контекст: AOI / visual inspection на металлургии,
штамповке, покрытии — царапины, трещины, пятна, вмятины.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.preprocessing import DenoiseMethod, preprocess
from src.utils import ensure_odd, logger, to_uint8


EdgeMethod = Literal["sobel", "canny", "laplacian", "combined"]


@dataclass
class Defect:
    """Описание одного обнаруженного дефекта."""

    id: int
    x: int
    y: int
    width: int
    height: int
    area: float
    perimeter: float
    compactness: float
    aspect_ratio: float
    label: str = "defect"

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Bounding box (x, y, w, h)."""
        return self.x, self.y, self.width, self.height

    def to_dict(self) -> Dict[str, Any]:
        """Сериализация в словарь."""
        return asdict(self)


@dataclass
class DetectionResult:
    """Результат полного пайплайна детекции."""

    defects: List[Defect] = field(default_factory=list)
    edges: Optional[np.ndarray] = None
    preprocessed: Optional[np.ndarray] = None
    binary_mask: Optional[np.ndarray] = None
    method: str = "canny"
    image_shape: Tuple[int, ...] = ()
    stats: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> Dict[str, float]:
        """Краткая статистика по дефектам."""
        return self.stats


# ---------------------------------------------------------------------------
# Выделение границ
# ---------------------------------------------------------------------------

def sobel_edges(
    gray: np.ndarray,
    ksize: int = 3,
    return_components: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Фильтр Собеля: градиенты по X, Y и магнитуда.

    Хорошо подчёркивает направленные дефекты (царапины, трещины).

    Args:
        gray: grayscale.
        ksize: размер ядра (1, 3, 5, 7).
        return_components: вернуть также gx, gy.

    Returns:
        magnitude (uint8) или (magnitude, gx, gy).
    """
    ksize = ensure_odd(ksize, minimum=1)
    if ksize > 7:
        ksize = 7
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    magnitude = cv2.magnitude(gx, gy)
    mag_u8 = to_uint8(magnitude)
    if return_components:
        return mag_u8, to_uint8(np.abs(gx)), to_uint8(np.abs(gy))
    return mag_u8


def canny_edges(
    gray: np.ndarray,
    threshold1: float = 50.0,
    threshold2: float = 150.0,
    aperture_size: int = 3,
    l2_gradient: bool = True,
) -> np.ndarray:
    """
    Детектор границ Canny.

    Даёт тонкие, связные края — удобно для поиска контуров дефектов.

    Args:
        gray: grayscale.
        threshold1: нижний порог гистерезиса.
        threshold2: верхний порог гистерезиса.
        aperture_size: размер ядра Собеля внутри Canny.
        l2_gradient: использовать L2-норму градиента.

    Returns:
        np.ndarray: бинарная карта границ (0/255).
    """
    aperture_size = ensure_odd(aperture_size, minimum=3)
    if aperture_size > 7:
        aperture_size = 7
    return cv2.Canny(
        gray,
        threshold1=float(threshold1),
        threshold2=float(threshold2),
        apertureSize=aperture_size,
        L2gradient=l2_gradient,
    )


def laplacian_edges(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    Лапласиан — вторая производная, чувствителен к точечным дефектам/пятнам.

    Args:
        gray: grayscale.
        ksize: размер ядра.

    Returns:
        np.ndarray: карта отклика (uint8).
    """
    ksize = ensure_odd(ksize, minimum=1)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
    return to_uint8(np.abs(lap))


def extract_edges(
    gray: np.ndarray,
    method: EdgeMethod = "canny",
    sobel_ksize: int = 3,
    canny_th1: float = 50.0,
    canny_th2: float = 150.0,
    laplacian_ksize: int = 3,
) -> np.ndarray:
    """
    Унифицированный интерфейс выделения границ.

    combined = max(Sobel magnitude thresholded, Canny) — компромисс
    для смешанных типов дефектов на металле.

    Args:
        gray: предобработанное grayscale.
        method: sobel | canny | laplacian | combined.
        sobel_ksize: ядро Sobel.
        canny_th1, canny_th2: пороги Canny.
        laplacian_ksize: ядро Laplacian.

    Returns:
        np.ndarray: карта границ (uint8).
    """
    method = method.lower()  # type: ignore[assignment]
    if method == "sobel":
        mag = sobel_edges(gray, ksize=sobel_ksize)
        # Бинаризация магнитуды для контуров
        _, binary = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    if method == "canny":
        return canny_edges(gray, threshold1=canny_th1, threshold2=canny_th2)
    if method == "laplacian":
        lap = laplacian_edges(gray, ksize=laplacian_ksize)
        _, binary = cv2.threshold(lap, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    if method == "combined":
        sob = extract_edges(gray, "sobel", sobel_ksize=sobel_ksize)
        can = canny_edges(gray, threshold1=canny_th1, threshold2=canny_th2)
        return cv2.bitwise_or(sob, can)
    raise ValueError(
        f"Неизвестный метод границ: {method}. "
        "Доступно: sobel, canny, laplacian, combined"
    )


def compare_edge_methods(gray: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Сравнивает Sobel / Canny / Laplacian / Combined на одном кадре.

    Returns:
        dict: имя метода → карта границ.
    """
    return {
        "sobel": extract_edges(gray, "sobel"),
        "canny": extract_edges(gray, "canny"),
        "laplacian": extract_edges(gray, "laplacian"),
        "combined": extract_edges(gray, "combined"),
    }


# ---------------------------------------------------------------------------
# Контуры и эвристики дефектов
# ---------------------------------------------------------------------------

def find_contours(
    edges: np.ndarray,
    mode: int = cv2.RETR_EXTERNAL,
    method: int = cv2.CHAIN_APPROX_SIMPLE,
) -> List[np.ndarray]:
    """
    Находит контуры на бинарной карте границ.

    Args:
        edges: бинарное изображение.
        mode: режим поиска OpenCV.
        method: аппроксимация контура.

    Returns:
        List[np.ndarray]: список контуров.
    """
    # Морфология: замыкание разрывов на царапинах
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(closed, mode, method)
    return list(contours)


def contour_compactness(contour: np.ndarray) -> float:
    """
    Компактность = 4π·S / P² (круг → 1, вытянутая царапина → малое значение).

    Args:
        contour: контур OpenCV.

    Returns:
        float: компактность (0..1+).
    """
    area = float(cv2.contourArea(contour))
    peri = float(cv2.arcLength(contour, True))
    if peri < 1e-6:
        return 0.0
    return float(4.0 * np.pi * area / (peri * peri))


def is_defect_contour(
    contour: np.ndarray,
    min_area: float = 80.0,
    max_area_ratio: float = 0.35,
    image_area: float = 1.0,
    min_perimeter: float = 30.0,
    max_compactness: float = 0.95,
    min_aspect: float = 0.05,
    max_aspect: float = 20.0,
) -> bool:
    """
    Эвристическая классификация контура как дефекта.

    Правила (промышленная логика QC):
    - слишком маленькая площадь → шум / пыль на оптике;
    - слишком большая → весь кадр / край детали (фон);
    - очень компактный + крупный → часто отверстие/край, отсекаем верх;
    - экстремальный aspect ratio допустим (длинные царапины).

    Args:
        contour: контур.
        min_area: мин. площадь в пикселях.
        max_area_ratio: макс. доля площади кадра.
        image_area: площадь изображения.
        min_perimeter: мин. периметр.
        max_compactness: макс. компактность (отсечь «идеальные» круги-шум).
        min_aspect, max_aspect: диапазон w/h.

    Returns:
        bool: True, если контур считаем дефектом.
    """
    area = float(cv2.contourArea(contour))
    if area < min_area:
        return False
    if image_area > 0 and area / image_area > max_area_ratio:
        return False

    peri = float(cv2.arcLength(contour, True))
    if peri < min_perimeter:
        return False

    x, y, w, h = cv2.boundingRect(contour)
    if w < 2 or h < 2:
        return False
    aspect = w / float(h)
    if aspect < min_aspect or aspect > max_aspect:
        return False

    comp = contour_compactness(contour)
    # Круглые блики часто имеют высокую компактность и умеренную площадь
    if comp > max_compactness and area < min_area * 4:
        return False

    return True


def contours_to_defects(
    contours: Sequence[np.ndarray],
    image_shape: Tuple[int, ...],
    min_area: float = 80.0,
    max_area_ratio: float = 0.35,
    min_perimeter: float = 30.0,
) -> List[Defect]:
    """
    Фильтрует контуры и формирует список Defect.

    Args:
        contours: все найденные контуры.
        image_shape: shape изображения (H, W[, C]).
        min_area: мин. площадь дефекта.
        max_area_ratio: макс. доля кадра.
        min_perimeter: мин. периметр.

    Returns:
        List[Defect]: отсортированный по площади (убывание).
    """
    h, w = image_shape[:2]
    image_area = float(h * w)
    defects: List[Defect] = []

    for cnt in contours:
        if not is_defect_contour(
            cnt,
            min_area=min_area,
            max_area_ratio=max_area_ratio,
            image_area=image_area,
            min_perimeter=min_perimeter,
        ):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = float(cv2.contourArea(cnt))
        peri = float(cv2.arcLength(cnt, True))
        comp = contour_compactness(cnt)
        aspect = bw / float(bh) if bh else 0.0
        defects.append(
            Defect(
                id=0,  # перенумеруем ниже
                x=int(x),
                y=int(y),
                width=int(bw),
                height=int(bh),
                area=area,
                perimeter=peri,
                compactness=comp,
                aspect_ratio=aspect,
                label=_heuristic_label(aspect, comp, area),
            )
        )

    defects.sort(key=lambda d: d.area, reverse=True)
    for i, d in enumerate(defects, start=1):
        d.id = i
    return defects


def _heuristic_label(aspect: float, compactness: float, area: float) -> str:
    """
    Грубая типология дефекта по геометрии (для подписей на кадре).

    Не заменяет классификатор NEU (crazing/inclusion/...), но полезна
    оператору линии для быстрой интерпретации.
    """
    if aspect > 3.5 or aspect < 0.28:
        return "scratch/crack"  # вытянутый — царапина / трещина
    if compactness > 0.55 and area > 200:
        return "spot/dent"  # компактный — пятно / вмятина
    if compactness < 0.2:
        return "crack"  # неровный вытянутый контур
    return "defect"


def compute_stats(
    defects: Sequence[Defect],
    image_shape: Tuple[int, ...],
) -> Dict[str, float]:
    """
    Считает производственные KPI инспекции.

    Returns:
        dict: count, total_area_px, area_percent, mean_area, max_area.
    """
    h, w = image_shape[:2]
    image_area = float(max(h * w, 1))
    total = float(sum(d.area for d in defects))
    count = len(defects)
    return {
        "count": float(count),
        "total_area_px": total,
        "area_percent": 100.0 * total / image_area,
        "mean_area": total / count if count else 0.0,
        "max_area": float(max((d.area for d in defects), default=0.0)),
        "image_width": float(w),
        "image_height": float(h),
    }


# ---------------------------------------------------------------------------
# Полный пайплайн
# ---------------------------------------------------------------------------

def detect_defects(
    image: np.ndarray,
    method: EdgeMethod = "combined",
    blur_ksize: int = 5,
    denoise_method: DenoiseMethod = "gaussian",
    use_clahe: bool = True,
    clahe_clip: float = 2.0,
    canny_th1: float = 50.0,
    canny_th2: float = 150.0,
    sobel_ksize: int = 3,
    min_area: float = 80.0,
    max_area_ratio: float = 0.35,
    min_perimeter: float = 30.0,
) -> DetectionResult:
    """
    Полный пайплайн обнаружения дефектов на одном кадре.

    Args:
        image: исходное BGR/grayscale.
        method: метод границ.
        blur_ksize: ядро размытия.
        denoise_method: gaussian | bilateral | none.
        use_clahe: применять CLAHE.
        clahe_clip: сила CLAHE.
        canny_th1, canny_th2: пороги Canny.
        sobel_ksize: ядро Sobel.
        min_area: мин. площадь дефекта (px).
        max_area_ratio: макс. доля площади кадра.
        min_perimeter: мин. периметр.

    Returns:
        DetectionResult: дефекты, карты границ, статистика.
    """
    if image is None or image.size == 0:
        raise ValueError("Пустое изображение — детекция невозможна")

    pre = preprocess(
        image,
        denoise_method=denoise_method,
        blur_ksize=blur_ksize,
        use_clahe=use_clahe,
        clahe_clip=clahe_clip,
    )
    edges = extract_edges(
        pre,
        method=method,
        sobel_ksize=sobel_ksize,
        canny_th1=canny_th1,
        canny_th2=canny_th2,
    )
    contours = find_contours(edges)
    defects = contours_to_defects(
        contours,
        image_shape=image.shape,
        min_area=min_area,
        max_area_ratio=max_area_ratio,
        min_perimeter=min_perimeter,
    )
    stats = compute_stats(defects, image.shape)

    # Бинарная маска дефектов (bbox-заполненная)
    mask = np.zeros(pre.shape[:2], dtype=np.uint8)
    for d in defects:
        cv2.rectangle(mask, (d.x, d.y), (d.x + d.width, d.y + d.height), 255, -1)

    logger.info(
        "Детекция [%s]: дефектов=%d, площадь=%.2f%%",
        method,
        int(stats["count"]),
        stats["area_percent"],
    )
    return DetectionResult(
        defects=defects,
        edges=edges,
        preprocessed=pre,
        binary_mask=mask,
        method=method,
        image_shape=tuple(image.shape),
        stats=stats,
    )


def evaluate_detection_simple(
    pred_count: int,
    gt_has_defect: bool,
) -> Dict[str, float]:
    """
    Упрощённая метрика на уровне изображения (есть дефект / нет).

    Для полноценного mAP нужен размеченный bbox-датасет (NEU-DET).
    Здесь — image-level TP/FP/FN для демо на sample.

    Args:
        pred_count: сколько дефектов нашёл алгоритм.
        gt_has_defect: есть ли дефект по разметке/имени файла.

    Returns:
        dict с tp, fp, fn (0/1).
    """
    pred_pos = pred_count > 0
    tp = 1.0 if pred_pos and gt_has_defect else 0.0
    fp = 1.0 if pred_pos and not gt_has_defect else 0.0
    fn = 1.0 if (not pred_pos) and gt_has_defect else 0.0
    tn = 1.0 if (not pred_pos) and (not gt_has_defect) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
