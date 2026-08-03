from pathlib import Path
import csv
import time

import torch

from main import (
    generate_gradcam,
    generate_gradcampp,
    load_model,
    predict,
)
from utils import save_comparison_result, save_individual_result


PROJECT_ROOT = Path(__file__).resolve().parent

SELECTED_IMAGES_DIR = PROJECT_ROOT / "selected_images"
SELECTED_CSV_PATH = SELECTED_IMAGES_DIR / "selected_images.csv"

RESULTS_DIR = PROJECT_ROOT / "results" / "selected_batch"

# 0이면 선별된 이미지 전체를 처리한다.
NUM_IMAGES = 20


def load_selected_images(
    csv_path: Path,
    num_images: int,
) -> list[Path]:
    """
    selected_images.csv에서 선별된 이미지 경로를 읽는다.
    """

    if not csv_path.exists():
        raise FileNotFoundError(
            "selected_images.csv를 찾을 수 없습니다.\n"
            "먼저 python select_images.py를 실행해 주세요.\n"
            f"예상 경로: {csv_path}"
        )

    image_paths: list[Path] = []

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            selected_path = Path(row["selected_path"])

            if selected_path.exists():
                image_paths.append(selected_path)
            else:
                print(
                    f"[경고] 이미지를 찾을 수 없습니다: "
                    f"{selected_path}"
                )

    if not image_paths:
        raise FileNotFoundError(
            "처리할 선별 이미지가 없습니다."
        )

    if num_images > 0:
        image_paths = image_paths[:num_images]

    return image_paths


def save_batch_result(
    image,
    gradcam_heatmap: torch.Tensor,
    gradcampp_heatmap: torch.Tensor,
    image_path: Path,
    class_name: str,
    confidence: float,
) -> Path:
    """
    이미지별 폴더를 만들고 비교 결과를 저장한다.
    """

    image_result_dir = RESULTS_DIR / image_path.stem

    image_result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_path = (
        image_result_dir / "comparison.png"
    )

    save_comparison_result(
        image=image,
        gradcam_heatmap=gradcam_heatmap,
        gradcampp_heatmap=gradcampp_heatmap,
        output_path=comparison_path,
        class_name=class_name,
        confidence=confidence,
    )

    save_individual_result(
        image=image,
        heatmap=gradcam_heatmap,
        output_dir=image_result_dir,
        stem=image_path.stem,
        method_name="gradcam",
    )

    save_individual_result(
        image=image,
        heatmap=gradcampp_heatmap,
        output_dir=image_result_dir,
        stem=image_path.stem,
        method_name="gradcam++",
    )

    original_path = (
        image_result_dir / "original.jpg"
    )

    image.save(original_path)

    return comparison_path


def main() -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("========================================")
    print("Selected Image Batch Comparison")
    print("========================================")
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    image_paths = load_selected_images(
        csv_path=SELECTED_CSV_PATH,
        num_images=NUM_IMAGES,
    )

    print(f"\n선별 이미지 폴더: {SELECTED_IMAGES_DIR}")
    print(f"처리 이미지 수: {len(image_paths)}")

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model, weights = load_model(device)

    total_start_time = time.perf_counter()

    success_count = 0
    failure_count = 0

    for image_number, image_path in enumerate(
        image_paths,
        start=1,
    ):
        print("\n" + "=" * 70)
        print(
            f"[{image_number}/{len(image_paths)}] "
            f"{image_path.name}"
        )
        print("=" * 70)

        image_start_time = time.perf_counter()

        try:
            (
                image,
                input_tensor,
                class_index,
                class_name,
                confidence,
            ) = predict(
                model=model,
                weights=weights,
                image_path=image_path,
                device=device,
            )

            gradcam_heatmap = generate_gradcam(
                model=model,
                input_tensor=input_tensor,
                class_index=class_index,
            )

            gradcampp_heatmap = generate_gradcampp(
                model=model,
                input_tensor=input_tensor,
                class_index=class_index,
            )

            comparison_path = save_batch_result(
                image=image,
                gradcam_heatmap=gradcam_heatmap,
                gradcampp_heatmap=gradcampp_heatmap,
                image_path=image_path,
                class_name=class_name,
                confidence=confidence,
            )

            elapsed_time = (
                time.perf_counter() - image_start_time
            )

            print("\n처리 완료")
            print(f"예측 클래스: {class_name}")
            print(f"Confidence: {confidence:.2f}%")
            print(f"저장 경로: {comparison_path}")
            print(f"처리 시간: {elapsed_time:.2f}초")

            success_count += 1

        except Exception as error:
            print("\n처리 실패")
            print(f"이미지: {image_path}")
            print(f"오류: {error}")

            failure_count += 1

        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()

    total_elapsed_time = (
        time.perf_counter() - total_start_time
    )

    print("\n" + "=" * 70)
    print("Batch Comparison 완료")
    print("=" * 70)
    print(f"전체 이미지: {len(image_paths)}장")
    print(f"성공: {success_count}장")
    print(f"실패: {failure_count}장")
    print(f"총 처리 시간: {total_elapsed_time:.2f}초")
    print(f"결과 폴더: {RESULTS_DIR}")


if __name__ == "__main__":
    main()