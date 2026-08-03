from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image


@dataclass
class FaithfulnessResult:
    """
    이미지 한 장에 대한 Faithfulness 평가 결과
    """

    original_confidence: float
    masked_confidence: float
    confidence_drop: float
    confidence_increase: bool


def resize_heatmap_to_image(
    heatmap: torch.Tensor,
    image_size: tuple[int, int],
) -> np.ndarray:
    """
    Heatmap을 원본 이미지 크기로 확대한다.

    Parameters
    ----------
    heatmap:
        [H, W] 크기의 0~1 Heatmap Tensor

    image_size:
        PIL 이미지의 (width, height)

    Returns
    -------
    resized_heatmap:
        원본 이미지 크기의 0~1 NumPy 배열
    """

    heatmap_np = heatmap.detach().cpu().numpy()
    heatmap_np = np.clip(heatmap_np, 0.0, 1.0)

    width, height = image_size

    resized_heatmap = cv2.resize(
        heatmap_np,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )

    return np.clip(
        resized_heatmap,
        0.0,
        1.0,
    ).astype(np.float32)


def create_masked_image(
    image: Image.Image,
    heatmap: torch.Tensor,
) -> Image.Image:
    """
    원본 이미지에 Heatmap을 Soft Mask로 적용한다.

    Heatmap 값이 높은 영역은 유지하고,
    낮은 영역은 어둡게 제거한다.
    """

    image_rgb = np.asarray(
        image.convert("RGB"),
        dtype=np.float32,
    )

    resized_heatmap = resize_heatmap_to_image(
        heatmap=heatmap,
        image_size=image.size,
    )

    # [H, W] -> [H, W, 1]
    mask = resized_heatmap[..., np.newaxis]

    masked_image = image_rgb * mask
    masked_image = np.clip(
        masked_image,
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(masked_image)


def get_class_confidence(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    class_index: int,
) -> float:
    """
    지정한 클래스의 Softmax Confidence를 반환한다.

    반환 단위는 0~1이다.
    """

    with torch.no_grad():
        logits = model(input_tensor)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

    confidence = probabilities[0, class_index].item()

    return confidence


def evaluate_faithfulness(
    model: torch.nn.Module,
    preprocess,
    image: Image.Image,
    heatmap: torch.Tensor,
    class_index: int,
    original_confidence: float,
    device: torch.device,
) -> FaithfulnessResult:
    """
    이미지 한 장에 대한 Average Drop 관련 값을 계산한다.

    Parameters
    ----------
    original_confidence:
        원본 이미지에서 지정 클래스의 Confidence
        0~1 범위로 입력해야 한다.
    """

    masked_image = create_masked_image(
        image=image,
        heatmap=heatmap,
    )

    masked_tensor = (
        preprocess(masked_image)
        .unsqueeze(0)
        .to(device)
    )

    masked_confidence = get_class_confidence(
        model=model,
        input_tensor=masked_tensor,
        class_index=class_index,
    )

    # Drop = max(0, 원본 Confidence - Masked Confidence)
    #        / 원본 Confidence
    confidence_drop = max(
        0.0,
        original_confidence - masked_confidence,
    ) / max(original_confidence, 1e-8)

    confidence_increase = (
        masked_confidence > original_confidence
    )

    return FaithfulnessResult(
        original_confidence=original_confidence,
        masked_confidence=masked_confidence,
        confidence_drop=confidence_drop,
        confidence_increase=confidence_increase,
    )