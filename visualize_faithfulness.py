from pathlib import Path
import csv

import matplotlib.pyplot as plt
import torch
from PIL import Image

from main import (
    generate_gradcam,
    generate_gradcampp,
    load_model,
)
from metrics import (
    create_masked_image,
    get_class_confidence,
)


PROJECT_ROOT = Path(__file__).resolve().parent

SELECTED_CSV_PATH = (
    PROJECT_ROOT
    / "selected_images"
    / "selected_images.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "faithfulness"
)

# 시각화할 이미지 수
NUM_IMAGES = 10


def load_selected_records(
    csv_path: Path,
    num_images: int,
) -> list[dict]:
    """선별 이미지 정보를 불러온다."""

    if not csv_path.exists():
        raise FileNotFoundError(
            f"selected_images.csv를 찾을 수 없습니다: {csv_path}"
        )

    records = []

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            image_path = Path(
                row["selected_path"]
            )

            if not image_path.exists():
                continue

            records.append(
                {
                    "image_path": image_path,
                    "class_index": int(
                        row["class_index"]
                    ),
                    "class_name": row["class_name"],
                }
            )

            if (
                num_images > 0
                and len(records) >= num_images
            ):
                break

    if not records:
        raise RuntimeError(
            "시각화할 이미지가 없습니다."
        )

    return records


def save_faithfulness_figure(
    image: Image.Image,
    gradcam_masked: Image.Image,
    gradcampp_masked: Image.Image,
    output_path: Path,
    class_name: str,
    original_confidence: float,
    gradcam_confidence: float,
    gradcampp_confidence: float,
) -> None:
    """Faithfulness 비교 이미지를 저장한다."""

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
    )

    axes[0].imshow(image)
    axes[0].set_title(
        f"Original\n"
        f"{original_confidence * 100:.2f}%"
    )

    axes[1].imshow(gradcam_masked)
    axes[1].set_title(
        f"Grad-CAM Masked\n"
        f"{gradcam_confidence * 100:.2f}%"
    )

    axes[2].imshow(gradcampp_masked)
    axes[2].set_title(
        f"Grad-CAM++ Masked\n"
        f"{gradcampp_confidence * 100:.2f}%"
    )

    for axis in axes:
        axis.axis("off")

    figure.suptitle(
        f"Faithfulness Comparison: {class_name}",
        fontsize=15,
    )

    figure.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def main() -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    records = load_selected_records(
        csv_path=SELECTED_CSV_PATH,
        num_images=NUM_IMAGES,
    )

    model, weights = load_model(device)
    preprocess = weights.transforms()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for index, record in enumerate(
        records,
        start=1,
    ):
        image_path = record["image_path"]
        class_index = record["class_index"]
        class_name = record["class_name"]

        print(
            f"[{index}/{len(records)}] "
            f"{image_path.name}"
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        input_tensor = (
            preprocess(image)
            .unsqueeze(0)
            .to(device)
        )

        original_confidence = get_class_confidence(
            model=model,
            input_tensor=input_tensor,
            class_index=class_index,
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

        gradcam_masked = create_masked_image(
            image=image,
            heatmap=gradcam_heatmap,
        )

        gradcampp_masked = create_masked_image(
            image=image,
            heatmap=gradcampp_heatmap,
        )

        gradcam_tensor = (
            preprocess(gradcam_masked)
            .unsqueeze(0)
            .to(device)
        )

        gradcampp_tensor = (
            preprocess(gradcampp_masked)
            .unsqueeze(0)
            .to(device)
        )

        gradcam_confidence = get_class_confidence(
            model=model,
            input_tensor=gradcam_tensor,
            class_index=class_index,
        )

        gradcampp_confidence = get_class_confidence(
            model=model,
            input_tensor=gradcampp_tensor,
            class_index=class_index,
        )

        output_path = (
            OUTPUT_DIR
            / f"{image_path.stem}_faithfulness.png"
        )

        save_faithfulness_figure(
            image=image,
            gradcam_masked=gradcam_masked,
            gradcampp_masked=gradcampp_masked,
            output_path=output_path,
            class_name=class_name,
            original_confidence=original_confidence,
            gradcam_confidence=gradcam_confidence,
            gradcampp_confidence=gradcampp_confidence,
        )

        print(
            f"Original: "
            f"{original_confidence * 100:.2f}%"
        )

        print(
            f"Grad-CAM: "
            f"{gradcam_confidence * 100:.2f}%"
        )

        print(
            f"Grad-CAM++: "
            f"{gradcampp_confidence * 100:.2f}%"
        )

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\nFaithfulness 시각화 완료")
    print(f"저장 폴더: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()