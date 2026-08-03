from pathlib import Path
import csv
import shutil
import time

import torch
from PIL import Image
from torchvision.models import VGG16_Weights, vgg16


PROJECT_ROOT = Path(__file__).resolve().parent

COCO_PATH_CANDIDATES = [
    PROJECT_ROOT / "datasets" / "coco2017" / "val2017",
    PROJECT_ROOT / "datasets" / "coco2017" / "coco2017" / "val2017",
]

OUTPUT_DIR = PROJECT_ROOT / "selected_images"
CSV_PATH = OUTPUT_DIR / "selected_images.csv"

MIN_CONFIDENCE = 50.0
MAX_SELECTED = 100
BATCH_SIZE = 32


def find_val2017_dir() -> Path:
    for path in COCO_PATH_CANDIDATES:
        if path.exists() and path.is_dir():
            return path

    raise FileNotFoundError(
        "COCO val2017 폴더를 찾을 수 없습니다."
    )


def load_model(
    device: torch.device,
) -> tuple[torch.nn.Module, VGG16_Weights]:
    weights = VGG16_Weights.DEFAULT
    model = vgg16(weights=weights)

    model = model.to(device)
    model.eval()

    return model, weights


def load_batch(
    image_paths: list[Path],
    preprocess,
    device: torch.device,
) -> torch.Tensor:
    tensors = []

    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        tensor = preprocess(image)
        tensors.append(tensor)

    return torch.stack(tensors).to(device)


def save_selected_image(
    image_path: Path,
    class_name: str,
    confidence: float,
) -> Path:
    safe_class_name = (
        class_name
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
    )

    output_name = (
        f"{image_path.stem}"
        f"_{safe_class_name}"
        f"_{confidence:.2f}.jpg"
    )

    output_path = OUTPUT_DIR / output_name

    shutil.copy2(
        image_path,
        output_path,
    )

    return output_path


def main() -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("======================================")
    print("COCO 이미지 자동 선별")
    print("======================================")
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    val_dir = find_val2017_dir()
    image_paths = sorted(val_dir.glob("*.jpg"))

    if not image_paths:
        raise FileNotFoundError(
            f"이미지를 찾을 수 없습니다: {val_dir}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model, weights = load_model(device)
    preprocess = weights.transforms()
    class_names = weights.meta["categories"]

    selected_records = []
    selected_count = 0

    start_time = time.perf_counter()

    total_batches = (
        len(image_paths) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for batch_index in range(total_batches):
        start = batch_index * BATCH_SIZE
        end = min(
            start + BATCH_SIZE,
            len(image_paths),
        )

        batch_paths = image_paths[start:end]

        input_tensor = load_batch(
            image_paths=batch_paths,
            preprocess=preprocess,
            device=device,
        )

        with torch.no_grad():
            logits = model(input_tensor)
            probabilities = torch.softmax(
                logits,
                dim=1,
            )

        top_probabilities, top_indices = torch.max(
            probabilities,
            dim=1,
        )

        for image_path, probability, class_index in zip(
            batch_paths,
            top_probabilities,
            top_indices,
        ):
            confidence = probability.item() * 100
            class_index_value = class_index.item()
            class_name = class_names[class_index_value]

            if confidence < MIN_CONFIDENCE:
                continue

            output_path = save_selected_image(
                image_path=image_path,
                class_name=class_name,
                confidence=confidence,
            )

            selected_records.append(
                {
                    "image_id": image_path.stem,
                    "original_path": str(image_path),
                    "selected_path": str(output_path),
                    "class_index": class_index_value,
                    "class_name": class_name,
                    "confidence": f"{confidence:.4f}",
                }
            )

            selected_count += 1

            print(
                f"[선별 {selected_count:03d}] "
                f"{image_path.name} | "
                f"{class_name} | "
                f"{confidence:.2f}%"
            )

            if selected_count >= MAX_SELECTED:
                break

        processed_count = min(
            end,
            len(image_paths),
        )

        print(
            f"진행률: "
            f"{processed_count}/{len(image_paths)}"
        )

        if selected_count >= MAX_SELECTED:
            break

    with CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:
        fieldnames = [
            "image_id",
            "original_path",
            "selected_path",
            "class_index",
            "class_name",
            "confidence",
        ]

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(selected_records)

    elapsed_time = time.perf_counter() - start_time

    print("\n======================================")
    print("자동 선별 완료")
    print("======================================")
    print(f"전체 이미지 수: {len(image_paths)}")
    print(f"선별 이미지 수: {selected_count}")
    print(f"최소 Confidence: {MIN_CONFIDENCE:.2f}%")
    print(f"저장 폴더: {OUTPUT_DIR}")
    print(f"CSV 파일: {CSV_PATH}")
    print(f"처리 시간: {elapsed_time:.2f}초")


if __name__ == "__main__":
    main()