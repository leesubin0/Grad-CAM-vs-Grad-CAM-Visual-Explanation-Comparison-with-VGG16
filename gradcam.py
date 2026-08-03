import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.forward_handle = self.target_layer.register_forward_hook(
            self._save_activations
        )

        self.backward_handle = self.target_layer.register_full_backward_hook(
            self._save_gradients
        )

    def _save_activations(self, module, input_data, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_index: int | None = None,
    ) -> tuple[torch.Tensor, int]:
        """
        Grad-CAM Heatmap을 생성한다.

        반환값
        -------
        heatmap:
            크기 [H, W]의 정규화된 Heatmap
        class_index:
            Heatmap 생성 기준이 된 클래스 인덱스
        """

        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)

        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())

        target_score = logits[:, class_index]
        target_score.backward()

        if self.activations is None:
            raise RuntimeError("Feature Map이 저장되지 않았습니다.")

        if self.gradients is None:
            raise RuntimeError("Gradient가 저장되지 않았습니다.")

        # Gradient를 공간 방향으로 평균
        # [B, C, H, W] -> [B, C, 1, 1]
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # 채널별 Feature Map에 중요도 Weight 적용
        cam = torch.sum(
            weights * self.activations,
            dim=1,
            keepdim=True,
        )

        # 양의 영향만 사용
        cam = F.relu(cam)

        # 입력 이미지 크기로 확대
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        # 0~1 정규화
        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)

        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        heatmap = cam[0, 0].detach().cpu()

        return heatmap, class_index

    def remove_hooks(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()