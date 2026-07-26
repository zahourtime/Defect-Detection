"""
CLI: прогон пайплайна дефектоскопии на data/raw или data/sample.

Использование:
    python run_pipeline.py
    python run_pipeline.py --input data/sample --method combined
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

from src.detection import compare_edge_methods, detect_defects
from src.preprocessing import preprocess
from src.utils import get_data_dir, get_figures_dir, list_images, load_image, setup_logging
from src.visualization import plot_edge_comparison, plot_pipeline_steps, save_result_images

logger = setup_logging()


def main() -> None:
    parser = argparse.ArgumentParser(description="Defect Detection pipeline")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Папка с изображениями (по умолчанию raw → sample)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="combined",
        choices=["sobel", "canny", "laplacian", "combined"],
    )
    parser.add_argument("--min-area", type=float, default=80.0)
    parser.add_argument("--blur", type=int, default=5)
    parser.add_argument("--canny-th1", type=float, default=50.0)
    parser.add_argument("--canny-th2", type=float, default=150.0)
    parser.add_argument("--limit", type=int, default=12, help="Макс. число кадров")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  DEFECT DETECTION — промышленный CV-пайплайн")
    print("=" * 60 + "\n")

    try:
        images = list_images(args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(f"❌ {exc}")
        print("Подсказка: python scripts/generate_samples.py")
        sys.exit(1)

    images = images[: args.limit]
    figures = get_figures_dir()
    processed = get_data_dir("processed")
    report_rows = []

    for idx, path in enumerate(images):
        logger.info("Обработка [%d/%d]: %s", idx + 1, len(images), path.name)
        try:
            image = load_image(path)
        except ValueError as exc:
            logger.warning("%s", exc)
            continue

        result = detect_defects(
            image,
            method=args.method,  # type: ignore[arg-type]
            blur_ksize=args.blur,
            canny_th1=args.canny_th1,
            canny_th2=args.canny_th2,
            min_area=args.min_area,
        )
        stem = path.stem
        save_result_images(image, result, stem=stem, output_dir=processed)

        fig_path = figures / f"{stem}_pipeline.png"
        plot_pipeline_steps(
            image,
            result,
            title=f"{path.name} | {args.method}",
            save_path=fig_path,
            show=False,
        )
        import matplotlib.pyplot as plt

        plt.close("all")

        # Сравнение методов на первом кадре
        if idx == 0:
            pre = preprocess(image, blur_ksize=args.blur)
            maps = compare_edge_methods(pre)
            plot_edge_comparison(
                pre,
                maps,
                save_path=figures / "edge_methods_comparison.png",
                show=False,
            )
            plt.close("all")

        report_rows.append(
            {
                "file": path.name,
                "method": args.method,
                "count": int(result.stats["count"]),
                "area_percent": round(result.stats["area_percent"], 3),
                "total_area_px": round(result.stats["total_area_px"], 1),
            }
        )

    report_path = ROOT / "reports" / "detection_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_rows, f, ensure_ascii=False, indent=2)

    print("\nРезультаты:")
    for row in report_rows:
        print(
            f"  • {row['file']}: defects={row['count']}, "
            f"area={row['area_percent']:.2f}%"
        )
    print(f"\nОтчёт: {report_path}")
    print(f"Фигуры: {figures}")
    print(f"Processed: {processed}\n")


if __name__ == "__main__":
    main()
