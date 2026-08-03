import torch
import torch.nn.functional as F


class GradCAMPlusPlus:
    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: torch.nn.Module,
    ) -> None:
        self.model = model
        self.target_layer = target_layer

        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self.forward_handle = self.target_layer.register_forward_hook(
            self._save_activations
        )

        self.backward_handle = self.target_layer.register_full_backward_hook(
            self._save_gradients
        )

    def _save_activations(
        self,
        module: torch.nn.Module,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        """Target Layer의 Feature Map을 저장한다."""

        self.activations = output.detach()

    def _save_gradients(
        self,
        module: torch.nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        """Target Layer 출력에 대한 Gradient를 저장한다."""

        if grad_output[0] is None:
            raise RuntimeError("Gradient 출력이 존재하지 않습니다.")

        self.gradients = grad_output[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_index: int | None = None,
    ) -> tuple[torch.Tensor, int]:
        """
        Grad-CAM++ Heatmap을 생성한다.

        Parameters
        ----------
        input_tensor:
            모델 입력 Tensor, 크기 [1, 3, H, W]

        class_index:
            설명할 클래스 인덱스다.
            지정하지 않으면 모델의 Top-1 예측 클래스를 사용한다.

        Returns
        -------
        heatmap:
            0~1 범위로 정규화된 [H, W] Heatmap

        class_index:
            Heatmap 생성 기준 클래스 인덱스
        """

        self.activations = None
        self.gradients = None

        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)

        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())

        target_score = logits[:, class_index].sum()
        target_score.backward()

        if self.activations is None:
            raise RuntimeError("Feature Map이 저장되지 않았습니다.")

        if self.gradients is None:
            raise RuntimeError("Gradient가 저장되지 않았습니다.")

        activations = self.activations
        gradients = self.gradients

        # Gradient의 2제곱과 3제곱
        gradients_power_2 = gradients.pow(2)
        gradients_power_3 = gradients.pow(3)

        # Grad-CAM++의 alpha 분모
        activation_sum = torch.sum(
            activations * gradients_power_3,
            dim=(2, 3),
            keepdim=True,
        )

        denominator = (
            2.0 * gradients_power_2
            + activation_sum
        )

        # 0으로 나누는 문제 방지
        alpha = gradients_power_2 / (
            denominator + 1e-8
        )

        # 양의 Gradient만 사용
        positive_gradients = F.relu(gradients)

        # 위치별 alpha와 Positive Gradient를 결합해
        # 채널별 중요도 Weight 계산
        weights = torch.sum(
            alpha * positive_gradients,
            dim=(2, 3),
            keepdim=True,
        )

        # 채널별 Feature Map 결합
        cam = torch.sum(
            weights * activations,
            dim=1,
            keepdim=True,
        )

        cam = F.relu(cam)

        # 입력 이미지 크기로 확대
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        # 0~1 정규화
        cam_min = cam.amin(
            dim=(2, 3),
            keepdim=True,
        )

        cam_max = cam.amax(
            dim=(2, 3),
            keepdim=True,
        )

        cam = (cam - cam_min) / (
            cam_max - cam_min + 1e-8
        )

        heatmap = cam[0, 0].detach().cpu()

        return heatmap, class_index

    def remove_hooks(self) -> None:
        """등록된 Hook을 제거한다."""

        self.forward_handle.remove()
        self.backward_handle.remove()