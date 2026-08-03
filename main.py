from pathlib import Path

import torch
from PIL import Image
from torchvision.models import VGG16_Weights, vgg16

from gradcam import GradCAM
from gradcampp import GradCAMPlusPlus
from utils import save_comparison_result, save_individual_result


PROJECT_ROOT = Path(__file__).resolve().parent

COCO_PATH_CANDIDATES = [
    PROJECT_ROOT / "datasets" / "coco2017" / "val2017",
    PROJECT_ROOT / "datasets" / "coco2017" / "coco2017" / "val2017",
]

RESULTS_DIR = PROJECT_ROOT / "results"


def find_val2017_dir() -> Path:
    """COCO val2017 폴더를 찾는다."""

    for path in COCO_PATH_CANDIDATES:
        if path.exists() and path.is_dir():
            return path

    searched_paths = "\n".join(
        f"- {path}" for path in COCO_PATH_CANDIDATES
    )

    raise FileNotFoundError(
        "COCO val2017 폴더를 찾을 수 없습니다.\n"
        f"{searched_paths}"
    )


def find_first_image(image_dir: Path) -> Path:
    """val2017 폴더에서 첫 번째 JPG 이미지를 찾는다."""

    image_paths = sorted(image_dir.glob("*.jpg"))

    if not image_paths:
        raise FileNotFoundError(
            f"JPG 이미지를 찾을 수 없습니다: {image_dir}"
        )

    return image_paths[0]


def load_model(
    device: torch.device,
) -> tuple[torch.nn.Module, VGG16_Weights]:
    """ImageNet 사전학습 VGG16을 불러온다."""

    weights = VGG16_Weights.DEFAULT
    model = vgg16(weights=weights)

    # Backward Hook과 In-place ReLU 충돌 방지
    for module in model.modules():
        if isinstance(module, torch.nn.ReLU):
            module.inplace = False

    model = model.to(device)
    model.eval()

    return model, weights


def predict(
    model: torch.nn.Module,
    weights: VGG16_Weights,
    image_path: Path,
    device: torch.device,
) -> tuple[Image.Image, torch.Tensor, int, str, float]:
    """VGG16으로 입력 이미지를 분류한다."""

    image = Image.open(image_path).convert("RGB")

    preprocess = weights.transforms()
    input_tensor = preprocess(image).unsqueeze(0).to(device)

    print(f"\n입력 이미지: {image_path.name}")
    print(f"원본 이미지 크기: {image.size}")
    print(f"입력 Tensor 크기: {tuple(input_tensor.shape)}")

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)

    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=5,
        dim=1,
    )

    class_names = weights.meta["categories"]

    print("\n========== Prediction ==========\n")

    for rank, (probability, class_index) in enumerate(
        zip(top_probabilities[0], top_indices[0]),
        start=1,
    ):
        index = class_index.item()
        class_name = class_names[index]
        confidence = probability.item() * 100

        print(
            f"{rank}. "
            f"{class_name:<30} "
            f"{confidence:6.2f}%"
        )

    top_class_index = top_indices[0][0].item()
    top_class_name = class_names[top_class_index]
    top_confidence = top_probabilities[0][0].item() * 100

    return (
        image,
        input_tensor,
        top_class_index,
        top_class_name,
        top_confidence,
    )


def generate_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    class_index: int,
) -> torch.Tensor:
    """Grad-CAM Heatmap을 생성한다."""

    target_layer = model.features[29]

    gradcam = GradCAM(
        model=model,
        target_layer=target_layer,
    )

    try:
        heatmap, _ = gradcam.generate(
            input_tensor=input_tensor,
            class_index=class_index,
        )
    finally:
        gradcam.remove_hooks()

    print("\n========== Grad-CAM ==========\n")
    print(f"Heatmap Shape: {tuple(heatmap.shape)}")
    print(f"Min: {heatmap.min().item():.4f}")
    print(f"Max: {heatmap.max().item():.4f}")

    return heatmap


def generate_gradcampp(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    class_index: int,
) -> torch.Tensor:
    """Grad-CAM++ Heatmap을 생성한다."""

    target_layer = model.features[29]

    gradcampp = GradCAMPlusPlus(
        model=model,
        target_layer=target_layer,
    )

    try:
        heatmap, _ = gradcampp.generate(
            input_tensor=input_tensor,
            class_index=class_index,
        )
    finally:
        gradcampp.remove_hooks()

    print("\n========== Grad-CAM++ ==========\n")
    print(f"Heatmap Shape: {tuple(heatmap.shape)}")
    print(f"Min: {heatmap.min().item():.4f}")
    print(f"Max: {heatmap.max().item():.4f}")

    return heatmap


def save_results(
    image: Image.Image,
    gradcam_heatmap: torch.Tensor,
    gradcampp_heatmap: torch.Tensor,
    image_path: Path,
    class_name: str,
    confidence: float,
) -> None:
    """Grad-CAM과 Grad-CAM++ 결과를 저장한다."""

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_path = (
        RESULTS_DIR
        / f"{image_path.stem}_comparison.png"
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
        output_dir=RESULTS_DIR,
        stem=image_path.stem,
        method_name="gradcam",
    )

    save_individual_result(
        image=image,
        heatmap=gradcampp_heatmap,
        output_dir=RESULTS_DIR,
        stem=image_path.stem,
        method_name="gradcam++",
    )

    print("\n========== Result ==========\n")
    print("결과 저장 완료")
    print(f"비교 이미지: {comparison_path}")


def main() -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    val2017_dir = find_val2017_dir()
    image_path = find_first_image(val2017_dir)

    print(f"\nCOCO 경로: {val2017_dir}")
    print(f"선택 이미지: {image_path}")

    model, weights = load_model(device)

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

    save_results(
        image=image,
        gradcam_heatmap=gradcam_heatmap,
        gradcampp_heatmap=gradcampp_heatmap,
        image_path=image_path,
        class_name=class_name,
        confidence=confidence,
    )


if __name__ == "__main__":
    main()