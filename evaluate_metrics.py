from pathlib import Path
import csv
import time

import numpy as np
import torch

from main import (
    generate_gradcam,
    generate_gradcampp,
    load_model,
    predict,
)
from metrics import evaluate_faithfulness


PROJECT_ROOT = Path(__file__).resolve().parent

SELECTED_IMAGES_DIR = PROJECT_ROOT / "selected_images"
SELECTED_CSV_PATH = (
    SELECTED_IMAGES_DIR / "selected_images.csv"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "metrics"
DETAIL_CSV_PATH = RESULTS_DIR / "metric_details.csv"
SUMMARY_CSV_PATH = RESULTS_DIR / "metric_summary.csv"

# 0이면 선별된 이미지 전체 사용
NUM_IMAGES = 50


def load_selected_images(
    csv_path: Path,
    num_images: int,
) -> list[Path]:
    """
    selected_images.csv에서 이미지 경로를 읽는다.
    """

    if not csv_path.exists():
        raise FileNotFoundError(
            "selected_images.csv를 찾을 수 없습니다.\n"
            "먼저 python select_images.py를 실행해 주세요."
        )

    image_paths: list[Path] = []

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            image_path = Path(row["selected_path"])

            if image_path.exists():
                image_paths.append(image_path)
            else:
                print(
                    f"[경고] 파일을 찾을 수 없습니다: "
                    f"{image_path}"
                )

    if not image_paths:
        raise FileNotFoundError(
            "평가할 선별 이미지가 없습니다."
        )

    if num_images > 0:
        image_paths = image_paths[:num_images]

    return image_paths


def calculate_summary(
    records: list[dict],
) -> list[dict]:
    """
    전체 평가 결과의 평균 지표를 계산한다.
    """

    gradcam_drops = np.array(
        [
            float(record["gradcam_drop"])
            for record in records
        ]
    )

    gradcampp_drops = np.array(
        [
            float(record["gradcampp_drop"])
            for record in records
        ]
    )

    gradcam_masked_confidences = np.array(
        [
            float(record["gradcam_masked_confidence"])
            for record in records
        ]
    )

    gradcampp_masked_confidences = np.array(
        [
            float(record["gradcampp_masked_confidence"])
            for record in records
        ]
    )

    gradcam_increase_count = sum(
        record["gradcam_increase"] == "True"
        for record in records
    )

    gradcampp_increase_count = sum(
        record["gradcampp_increase"] == "True"
        for record in records
    )

    gradcam_win_count = sum(
        record["winner"] == "Grad-CAM"
        for record in records
    )

    gradcampp_win_count = sum(
        record["winner"] == "Grad-CAM++"
        for record in records
    )

    tie_count = sum(
        record["winner"] == "Tie"
        for record in records
    )

    num_samples = len(records)

    summary = [
        {
            "method": "Grad-CAM",
            "num_images": num_samples,
            "average_drop_percent": (
                gradcam_drops.mean() * 100
            ),
            "increase_in_confidence_percent": (
                gradcam_increase_count
                / num_samples
                * 100
            ),
            "average_masked_confidence_percent": (
                gradcam_masked_confidences.mean()
                * 100
            ),
            "win_rate_percent": (
                gradcam_win_count
                / num_samples
                * 100
            ),
            "win_count": gradcam_win_count,
            "tie_count": tie_count,
        },
        {
            "method": "Grad-CAM++",
            "num_images": num_samples,
            "average_drop_percent": (
                gradcampp_drops.mean() * 100
            ),
            "increase_in_confidence_percent": (
                gradcampp_increase_count
                / num_samples
                * 100
            ),
            "average_masked_confidence_percent": (
                gradcampp_masked_confidences.mean()
                * 100
            ),
            "win_rate_percent": (
                gradcampp_win_count
                / num_samples
                * 100
            ),
            "win_count": gradcampp_win_count,
            "tie_count": tie_count,
        },
    ]

    return summary


def save_detail_csv(records: list[dict]) -> None:
    """
    이미지별 평가 결과를 CSV로 저장한다.
    """

    if not records:
        return

    with DETAIL_CSV_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(records[0].keys()),
        )

        writer.writeheader()
        writer.writerows(records)


def save_summary_csv(
    summary: list[dict],
) -> None:
    """
    전체 평균 평가 결과를 CSV로 저장한다.
    """

    with SUMMARY_CSV_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(summary[0].keys()),
        )

        writer.writeheader()
        writer.writerows(summary)


def print_summary(
    summary: list[dict],
) -> None:
    """
    최종 정량 평가 결과를 출력한다.
    """

    print("\n" + "=" * 75)
    print("Grad-CAM vs Grad-CAM++ 정량 평가 결과")
    print("=" * 75)

    for result in summary:
        print(f"\n[{result['method']}]")
        print(
            f"Average Drop: "
            f"{result['average_drop_percent']:.2f}%"
        )
        print(
            f"Increase in Confidence: "
            f"{result['increase_in_confidence_percent']:.2f}%"
        )
        print(
            f"Average Masked Confidence: "
            f"{result['average_masked_confidence_percent']:.2f}%"
        )
        print(
            f"Win Rate: "
            f"{result['win_rate_percent']:.2f}%"
        )
        print(
            f"Win Count: "
            f"{result['win_count']}"
        )


def main() -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("========================================")
    print("Grad-CAM vs Grad-CAM++ 정량 평가")
    print("========================================")
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    image_paths = load_selected_images(
        csv_path=SELECTED_CSV_PATH,
        num_images=NUM_IMAGES,
    )

    print(f"평가 이미지 수: {len(image_paths)}")

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model, weights = load_model(device)
    preprocess = weights.transforms()

    records: list[dict] = []

    start_time = time.perf_counter()

    for image_number, image_path in enumerate(
        image_paths,
        start=1,
    ):
        print(
            f"\n[{image_number}/{len(image_paths)}] "
            f"{image_path.name}"
        )

        try:
            (
                image,
                input_tensor,
                class_index,
                class_name,
                confidence_percent,
            ) = predict(
                model=model,
                weights=weights,
                image_path=image_path,
                device=device,
            )

            # predict()는 % 단위로 반환하므로
            # 0~1 범위로 변환한다.
            original_confidence = (
                confidence_percent / 100.0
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

            gradcam_result = evaluate_faithfulness(
                model=model,
                preprocess=preprocess,
                image=image,
                heatmap=gradcam_heatmap,
                class_index=class_index,
                original_confidence=original_confidence,
                device=device,
            )

            gradcampp_result = evaluate_faithfulness(
                model=model,
                preprocess=preprocess,
                image=image,
                heatmap=gradcampp_heatmap,
                class_index=class_index,
                original_confidence=original_confidence,
                device=device,
            )

            confidence_difference = (
                gradcam_result.masked_confidence
                - gradcampp_result.masked_confidence
            )

            if abs(confidence_difference) < 1e-6:
                winner = "Tie"
            elif confidence_difference > 0:
                winner = "Grad-CAM"
            else:
                winner = "Grad-CAM++"

            record = {
                "image_name": image_path.name,
                "class_index": class_index,
                "class_name": class_name,
                "original_confidence": (
                    original_confidence
                ),
                "gradcam_masked_confidence": (
                    gradcam_result.masked_confidence
                ),
                "gradcam_drop": (
                    gradcam_result.confidence_drop
                ),
                "gradcam_increase": (
                    str(
                        gradcam_result
                        .confidence_increase
                    )
                ),
                "gradcampp_masked_confidence": (
                    gradcampp_result.masked_confidence
                ),
                "gradcampp_drop": (
                    gradcampp_result.confidence_drop
                ),
                "gradcampp_increase": (
                    str(
                        gradcampp_result
                        .confidence_increase
                    )
                ),
                "winner": winner,
            }

            records.append(record)

            print(
                f"원본 Confidence: "
                f"{original_confidence * 100:.2f}%"
            )

            print(
                f"Grad-CAM Masked: "
                f"{gradcam_result.masked_confidence * 100:.2f}% | "
                f"Drop: "
                f"{gradcam_result.confidence_drop * 100:.2f}%"
            )

            print(
                f"Grad-CAM++ Masked: "
                f"{gradcampp_result.masked_confidence * 100:.2f}% | "
                f"Drop: "
                f"{gradcampp_result.confidence_drop * 100:.2f}%"
            )

            print(f"Winner: {winner}")

        except Exception as error:
            print(f"평가 실패: {error}")

        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if not records:
        raise RuntimeError(
            "정상적으로 평가된 이미지가 없습니다."
        )

    save_detail_csv(records)

    summary = calculate_summary(records)

    save_summary_csv(summary)
    print_summary(summary)

    elapsed_time = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 75)
    print(f"평가 성공 이미지: {len(records)}장")
    print(f"총 처리 시간: {elapsed_time:.2f}초")
    print(f"상세 결과: {DETAIL_CSV_PATH}")
    print(f"요약 결과: {SUMMARY_CSV_PATH}")


if __name__ == "__main__":
    main()