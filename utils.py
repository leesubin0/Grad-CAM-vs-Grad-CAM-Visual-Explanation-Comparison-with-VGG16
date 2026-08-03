from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def tensor_to_heatmap(heatmap: torch.Tensor) -> np.ndarray:
    """Heatmap Tensor를 0~1 범위의 NumPy 배열로 변환한다."""

    heatmap_np = heatmap.detach().cpu().numpy()
    heatmap_np = np.clip(heatmap_np, 0.0, 1.0)

    return heatmap_np.astype(np.float32)


def resize_heatmap(
    heatmap: np.ndarray,
    image_size: tuple[int, int],
) -> np.ndarray:
    """Heatmap을 원본 이미지 크기로 조정한다."""

    width, height = image_size

    return cv2.resize(
        heatmap,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )


def apply_colormap(heatmap: np.ndarray) -> np.ndarray:
    """0~1 Heatmap에 JET Color Map을 적용한다."""

    heatmap_uint8 = np.uint8(255 * heatmap)

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET,
    )

    return cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB,
    )


def create_overlay(
    image: Image.Image,
    heatmap: torch.Tensor,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """원본 이미지와 Heatmap을 합성한다."""

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha는 0과 1 사이여야 합니다.")

    image_rgb = np.asarray(image.convert("RGB"))

    heatmap_np = tensor_to_heatmap(heatmap)
    heatmap_np = resize_heatmap(
        heatmap_np,
        image.size,
    )

    colored_heatmap = apply_colormap(heatmap_np)

    overlay = cv2.addWeighted(
        image_rgb,
        1.0 - alpha,
        colored_heatmap,
        alpha,
        0,
    )

    return colored_heatmap, overlay


def save_comparison_result(
    image: Image.Image,
    gradcam_heatmap: torch.Tensor,
    gradcampp_heatmap: torch.Tensor,
    output_path: Path,
    class_name: str,
    confidence: float,
    alpha: float = 0.45,
) -> None:
    """
    원본, Grad-CAM, Grad-CAM++ 결과를 하나의 이미지로 저장한다.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    gradcam_colored, gradcam_overlay = create_overlay(
        image=image,
        heatmap=gradcam_heatmap,
        alpha=alpha,
    )

    gradcampp_colored, gradcampp_overlay = create_overlay(
        image=image,
        heatmap=gradcampp_heatmap,
        alpha=alpha,
    )

    figure, axes = plt.subplots(
        1,
        5,
        figsize=(25, 5),
    )

    axes[0].imshow(image)
    axes[0].set_title("Original Image")

    axes[1].imshow(gradcam_colored)
    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(gradcam_overlay)
    axes[2].set_title("Grad-CAM Overlay")

    axes[3].imshow(gradcampp_colored)
    axes[3].set_title("Grad-CAM++ Heatmap")

    axes[4].imshow(gradcampp_overlay)
    axes[4].set_title("Grad-CAM++ Overlay")

    for axis in axes:
        axis.axis("off")

    figure.suptitle(
        f"VGG16 Prediction: {class_name} "
        f"({confidence:.2f}%)",
        fontsize=16,
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_individual_result(
    image: Image.Image,
    heatmap: torch.Tensor,
    output_dir: Path,
    stem: str,
    method_name: str,
    alpha: float = 0.45,
) -> None:
    """Heatmap과 Overlay를 개별 이미지로 저장한다."""

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    colored_heatmap, overlay = create_overlay(
        image=image,
        heatmap=heatmap,
        alpha=alpha,
    )

    method_file_name = method_name.lower().replace("+", "plus")

    heatmap_path = (
        output_dir
        / f"{stem}_{method_file_name}_heatmap.jpg"
    )

    overlay_path = (
        output_dir
        / f"{stem}_{method_file_name}_overlay.jpg"
    )

    Image.fromarray(colored_heatmap).save(heatmap_path)
    Image.fromarray(overlay).save(overlay_path)