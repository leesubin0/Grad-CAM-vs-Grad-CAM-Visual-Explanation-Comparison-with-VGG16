# Grad-CAM-vs-Grad-CAM-Visual-Explanation-Comparison-with-VGG16
PyTorch implementation and comparison of Grad-CAM and Grad-CAM++ using an ImageNet-pretrained VGG16. Includes qualitative visualization, Faithfulness evaluation (Average Drop, Increase in Confidence, Win Rate), and performance analysis.
---
Paper:
[Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391)
[Grad-CAM++: Improved Visual Explanations for Deep Convolutional Networks](https://arxiv.org/abs/1710.11063)


Paper Review:
[[논문 리뷰] Grad-CAM - Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization (2017)](https://velog.io/@keepbini366/%EB%85%BC%EB%AC%B8-%EB%A6%AC%EB%B7%B0-Grad-CAM-Grad-CAM-Visual-Explanations-from-Deep-Networks-via-Gradient-based-Localization-2017)
[[논문 리뷰] Grad-CAM++ - Improved Visual Explanations for Deep Convolutional Networks(2018)](https://velog.io/@keepbini366/%EB%85%BC%EB%AC%B8-%EB%A6%AC%EB%B7%B0-Grad-CAM-Improved-Visual-Explanations-for-Deep-Convolutional-Networks2018-ons4r2jf)


GitHub: [Grad-CAM-vs-Grad-CAM-Visual-Explanation-Comparison-with-VGG16](https://github.com/leesubin0/Grad-CAM-vs-Grad-CAM-Visual-Explanation-Comparison-with-VGG16)

---

## 우선...
- CNN은 높은 성능을 보이지만 내부 판단 과정은 Black Box에 가까움. 
- XAI는 모델이 어떤 근거로 예측했는지 설명하기 위해 등장했고, Grad-CAM은 대표적인 CNN 설명 기법.
- 이후 Grad-CAM의 한계를 개선하기 위해 Grad-CAM++가 제안되었음. 

> ### ImageNet으로 학습된 VGG16을 이용해서 Grad-CAM과 Grad-CAM++를 직접 구현하고 비교했음. 여러 이미지를 대상으로 두 기법의 Heatmap을 비교하면서 어떤 차이가 발생하는지 분석해 보았음.

---

## Grad-CAM이란?
#### : Gradient-weighted Class Activation Mapping

CNN이 특정 클래스를 예측할 때 어떤 영역을 중요하게 활용했는지 시각적으로 보여주는 XAI 기법.

기존 CAM은 네트워크 구조를 수정해야만 적용할 수 있었지만, 
Grad-CAM은 Gradient 정보를 이용해서 모델 구조를 변경하지 않고도 대부분의 CNN 모델에 적용할 수 있다는 장점이 있음.

Grad-CAM은 먼저 예측한 클래스의 Score를 기준으로 역전파를 수행해서 마지막 Convolution Layer의 Gradient를 계산하는 방식임. 
그 후, Gradient를 이용해 각 Feature Map의 중요도를 구하고, 이를 Feature Map과 결합해서 최종 Heatmap을 생성함.
그렇게 생성된 Heatmap을 원본 이미지 위에 Overlay하면 모델이 예측 과정에서 중요하게 활용한 영역을 직관적으로 확인할 수 있는 것.

#### 하지만 Grad-CAM은 여러 객체가 동시에 존재하는 이미지나 크기가 작은 객체에서는 중요한 영역을 충분히 표현하지 못하는 경우가 있으며, 이러한 한계를 개선하기 위해 Grad-CAM++가 제안됨!

--- 

## Grad-CAM++란?
#### : Improved Visual Explanations for Deep Convolutional Networks

기존 Grad-CAM의 설명 성능을 개선하기 위해 제안된 XAI 기법.

기존 Grad-CAM은 Feature Map마다 하나의 가중치를 계산하기 때문에 여러 객체가 존재하거나 객체의 일부만 강조되는 경우가 발생할 수 있음.

Grad-CAM++는 이러한 문제를 해결하기 위해 Positive Gradient를 더욱 정교하게 반영하는 새로운 Weight 계산 방식을 제안했음. 
Pixel 단위의 정보를 활용해서 각 Feature Map의 중요도를 계산함으로써 객체 전체를 보다 자연스럽게 강조할 수 있는 것. 

결과적으로, 하나의 이미지 안에 동일한 객체가 여러 개 존재하는 경우나 작은 객체를 포함하는 상황에서도 기존 Grad-CAM보다 더욱 세밀하고 안정적인 Heatmap을 생성할 수 있음. 

---

> ### 같은 VGG16 모델과 동일한 입력 이미지를 사용해서 Grad-CAM과 Grad-CAM++의 결과를 비교하고, 두 기법이 실제로 어떤 차이를 보이는지 직접 확인해 보도록 함. 

---

## 프로젝트 환경
- **PyTorch** 기반 구현
- ImageNet으로 사전 학습된 **VGG16**을 Backbone 모델로 사용.

**Grad-CAM과 Grad-CAM++ 모두 동일한 모델과 동일한 입력 이미지를 사용하여 Heatmap을 생성했고, 
두 기법의 차이를 비교하는 데 초점을 맞춤. **

## 개발 환경

| 항목         | 내용                                     |
| ---------- | -------------------------------------- |
| Language   | Python 3.10                            |
| Framework  | PyTorch                                |
| Library    | torchvision, OpenCV, NumPy, Matplotlib |
| Model      | VGG16 (ImageNet Pretrained)            |
| XAI Method | Grad-CAM, Grad-CAM++                   |
| OS         | Windows 10                             |
| GPU        | NVIDIA RTX 2070 (CUDA)                 |

---

# 프로젝트 구조

프로젝트는 Grad-CAM과 Grad-CAM++를 각각 독립적으로 구현한 뒤, 하나의 비교 스크립트에서 두 결과를 동시에 확인할 수 있도록 구성했음.
```
gradcam_compare/
├── datasets/
│   └── coco2017/
│       └── val2017/
│
├── selected_images/
│   ├── selected_images.csv
│   └── 선별된 이미지 파일
│
├── results/
│   ├── batch/
│   ├── selected_batch/
│   └── metrics/
│       ├── metric_details.csv
│       ├── metric_summary.csv
│       ├── faithfulness/
│       └── visualizations/
│
├── gradcam.py
├── gradcampp.py
├── utils.py
├── metrics.py
├── main.py
├── batch_compare.py
├── select_images.py
├── evaluate_metrics.py
├── visualize_metrics.py
└── visualize_faithfulness.py
```
---

## 실험 데이터셋

Grad-CAM과 Grad-CAM++를 비교하기 위한 데이터셋으로 `COCO 2017 Validation Set`을 사용했음.

`COCO 데이터셋`은 한 장의 이미지 안에 사람, 자동차, 동물, 가구 등의 여러 객체가 함께 등장하는 경우가 많음. 
=> 단일 객체 중심 이미지뿐만 아니라 
- 여러 객체가 동시에 존재하는 이미지
- 객체 & 배경 복잡하게 섞인 이미지
- 상대적으로 작은 객체가 포함된 이미지

같은 상황을 분석하기에 적합하다고 판단했음.
#### 다만 VGG16은 ImageNet의 1,000개 클래스를 기준으로 학습된 단일 이미지 분류 모델
#### COCO는 80개 객체 클래스를 사용하는 객체 탐지 데이터셋.

> #### => COCO 이미지를 그대로 VGG16에 입력하면 이미지 전체에서 가장 두드러지는 특징을 기준으로 ImageNet 클래스 하나를 예측하게 됨.
>
> ex. 식탁, 의자, 창문 등이 함께 존재하는 실내 이미지에 대해
grand piano
dining table
restaurant
cabinet
window shade
이렇게 하나로 예측할 수 있는 것
> 근데 이거는 모델 학습이 잘못된 것이 아니라, VGG16의 학습 데이터와 COCO 데이터의 목적 및 클래스 체계가 서로 다르기 때문

### => 그러면 이미지 자동 선별을 진행하자
COCO 이미지를 random으로 사용하면 VGG16의 예측 신뢰도가 지나치게 낮은 이미지가 많이 포함될 수 있음.

설명 기법을 비교하려면 우선 모델이 비교적 명확한 판단을 내린 이미지가 필요하다고 판단했음. 
이에 COCO val2017 전체 이미지에 대해 VGG16 추론을 수행하고, `Top-1 Confidence`가 일정 수준 이상인 이미지를 자동으로 선별했음.

> 선별 조건
- Top-1 Confidence가 50% 이상인 이미지
- 최대 100장까지 선별
- 선별된 이미지를 별도의 폴더에 복사
- 이미지 ID, 예측 클래스, Confidence 등을 CSV 파일로 저장

> ### => 모델이 충분한 Confidence를 보이는 이미지만을 대상으로 Grad-CAM과 Grad-CAM++를 비교할 수 있도록 했음

---
## VGG16 모델 구성

ImageNet으로 사전 학습된 VGG16을 불러온 다음 평가 모드로 설정했음
```
weights = VGG16_Weights.DEFAULT
model = vgg16(weights=weights)

model = model.to(device)
model.eval()
```

전처리는 사전 학습 가중치와 동일한 조건을 유지하기 위해 `VGG16_Weights.DEFAULT`에서 제공하는 Transform 사용
```
preprocess = weights.transforms()
```
입력 이미지는 다음 크기의 Tensor로 변환됨.
```
[1, 3, 224, 224]
```

각 차원의 의미는 다음과 같음.
```
1   : Batch Size
3   : RGB Channel
224 : Height
224 : Width
```

---
## In-place ReLU 문제 해결

VGG16의 ReLU Layer는 기본적으로 다음과 같이 설정되어 있음.
```
ReLU(inplace=True)
```
inplace=True는 기존 Tensor의 값을 직접 수정해서 메모리를 절약하는 방식임.

하지만 Grad-CAM 구현을 위해 `register_full_backward_hook()`을 사용했을 때, 
In-place 연산이 Autograd의 Gradient 계산과 충돌하는 문제가 발생했음.
```
RuntimeError:
Output 0 of BackwardHookFunctionBackward is a view
and is being modified inplace.
```
이를 해결하기 위해 VGG16 내부의 모든 ReLU Layer를 `inplace=False`로 변경했음.
```
for module in model.modules():
    if isinstance(module, torch.nn.ReLU):
        module.inplace = False
```
이후 Feature Map과 Gradient를 정상적으로 저장할 수 있었음.

---
## Target Layer 선정

Grad-CAM과 Grad-CAM++는 모두 VGG16의 **마지막 Convolution Block을 기준**으로 Heatmap을 생성했음.

VGG16의 마지막 부분은 다음과 같이 구성되어 있음.
```
features[28] : Conv2d
features[29] : ReLU
features[30] : MaxPool2d
```
이번 구현에서는 마지막 Convolution 연산 이후의 활성화값을 사용하기 위해 다음 Layer를 Target Layer로 설정했음.
```
target_layer = model.features[29]
```
**★ 초기에는 `features[28]`을 사용했지만, 해당 Layer의 출력에는 음수 Activation이 포함될 수 있었음.**

**★ Grad-CAM++에서는 계산된 CAM에 최종 ReLU를 적용하기 때문에, CAM 전체가 음수가 되면 Heatmap이 모두 0으로 사라지는 현상이 발생했음.**

**★ => ReLU를 통과한 마지막 Feature Map인 `features[29]`를 사용해서 두 기법의 조건을 동일하게 맞췄음.**

---
## Grad-CAM 구현

Grad-CAM을 구현하기 위해 Target Layer에 Forward Hook과 Backward Hook을 등록했음.
```
self.forward_handle = self.target_layer.register_forward_hook(
    self._save_activations
)

self.backward_handle = self.target_layer.register_full_backward_hook(
    self._save_gradients
)
```
Forward Hook에서는 Target Layer의 Feature Map을 저장했음.
```
def _save_activations(self, module, input_data, output):
    self.activations = output.detach()
```
Backward Hook에서는 해당 Feature Map에 대한 Gradient를 저장했음.
```
def _save_gradients(self, module, grad_input, grad_output):
    self.gradients = grad_output[0].detach()
```
Grad-CAM의 전체 처리 과정은 다음과 같음.
```
입력 이미지 Forward
        ↓
Target Layer Feature Map 저장
        ↓
설명할 클래스 Score 선택
        ↓
Backward 수행
        ↓
Target Layer Gradient 저장
        ↓
Gradient Global Average Pooling
        ↓
채널별 Weight 계산
        ↓
Feature Map과 Weight 결합
        ↓
ReLU 및 정규화
        ↓
Grad-CAM Heatmap 생성
```
각 Feature Map의 채널별 가중치는 Gradient를 공간 방향으로 평균해서 구했음.
```
weights = self.gradients.mean(
    dim=(2, 3),
    keepdim=True,
)
```
이후 Feature Map과 가중치를 곱한 뒤 채널 방향으로 합산했음.
```
cam = torch.sum(
    weights * self.activations,
    dim=1,
    keepdim=True,
)
```
마지막으로 양의 영향만 남기기 위해 ReLU를 적용하고, 입력 이미지 크기로 확대했음.
```
cam = F.relu(cam)

cam = F.interpolate(
    cam,
    size=input_tensor.shape[-2:],
    mode="bilinear",
    align_corners=False,
)
```

---
## Grad-CAM++ 구현

Grad-CAM++도 똑같이 Feature Map과 Gradient를 저장하지만, 
채널별 Weight를 계산하는 과정에서 차이가 있음.

**Grad-CAM**은 하나의 Feature Map에 대해 **Gradient의 평균값 하나를 Weight**로 사용함.
```
[Grad-CAM]
Gradient 공간 평균
        ↓
Feature Map마다 하나의 Weight
```
이와 달리 **Grad-CAM++**는 **각 위치의 Gradient 정보를 이용해서 Pixel별 중요도 계수인 alpha를 계산**함.

```
[Grad-CAM++]
Gradient 제곱 및 세제곱 계산
        ↓
Pixel별 alpha 계산
        ↓
Positive Gradient 반영
        ↓
채널별 Weight 계산
```
구현에서는 Gradient의 제곱과 세제곱을 계산했음.
```
gradients_power_2 = gradients.pow(2)
gradients_power_3 = gradients.pow(3)
```
이후 Activation과 Gradient 정보를 이용해서 위치별 alpha를 계산했음.
```
activation_sum = activations.sum(
    dim=(2, 3),
    keepdim=True,
)

denominator = (
    2.0 * gradients_power_2
    + activation_sum * gradients_power_3
)

alpha = gradients_power_2 / (
    denominator + 1e-8
)
```
**Positive Gradient만 반영**한 다음,
위치별 alpha와 결합해서 채널별 Weight를 계산했음.
```
positive_gradients = torch.relu(gradients)

weights = (
    alpha * positive_gradients
).sum(
    dim=(2, 3),
    keepdim=True,
)
```
이후 Grad-CAM과 똑같이 Feature Map과 Weight를 결합해서 최종 Heatmap을 생성했음.

---
## 정성적 비교

선별된 이미지에 대해 `Grad-CAM`, `Grad-CAM++`를 동시에 실행하고 다음 결과를 저장했음.

- Original Image
- Grad-CAM Heatmap
- Grad-CAM Overlay
- Grad-CAM++ Heatmap
- Grad-CAM++ Overlay

각 이미지별 결과는 다음과 같이 저장되도록 구성했음.
```
results/
└── selected_batch/
    └── 이미지별 폴더/
        ├── original.jpg
        ├── comparison.png
        ├── gradcam_heatmap.jpg
        ├── gradcam_overlay.jpg
        ├── gradcamplusplus_heatmap.jpg
        └── gradcamplusplus_overlay.jpg
```
같은 모델, 같은 Target Layer, 같은 입력 이미지, 같은 예측 클래스를 사용했기 때문에 
**두 Heatmap의 차이는 오직 Weight 계산 방식에서 발생한 것으로 볼 수 있음! **

![](https://velog.velcdn.com/images/keepbini366/post/ae614188-53de-4e6e-b9b2-760f1da8211e/image.png)

> Racket
: 테니스 선수가 라켓을 들고 있는 장면.
- Grad-CAM은 선수의 하체와 코트 일부까지 넓게 활성화하는 모습을 보임.
- 반면 Grad-CAM++는 라켓이 위치한 영역과 선수 주변을 상대적으로 더 집중해서 강조함. 

객체 전체를 넓게 보는 Grad-CAM과 달리, Grad-CAM++는 예측에 직접적으로 기여한 영역을 조금 더 선명하게 표현하는 경향을 확인할 수 있음. 

![](https://velog.velcdn.com/images/keepbini366/post/e6f23240-4dcb-4be2-b1c9-f5d4dad0535c/image.png)
> Steel Arch Bridge
: 교량 이미지
두 기법 모두 교량 상단 구조물을 주요 근거로 사용함.
- Grad-CAM은 교량 일부 영역을 활성화했고, 주변 배경에도 일부 활성화가 나타남. 
- Grad-CAM++는 교량 상부 아치 구조를 중심으로 조금 더 집중되고 활성화된 Heatmap을 생성함. 

교량 아치 구조를 보다 명확하게 강조하는 모습을 확인할 수 있었음. 

![](https://velog.velcdn.com/images/keepbini366/post/fc468559-8770-4e3d-a144-c4bf5de9cd00/image.png)
> Brown Bear
: 곰 이미지
- Grad-CAM은 귀를 중심으로 활성화하는 경향 존재.
- Grad-CAM++는 귀뿐만 아니라, 얼굴 영역까지 곰의 main 특징을 중심으로 상대적으로 집중된 Heatmap을 생성함. 

Grad-CAM++가 객체 특징을 조금 더 세밀하게 표현하는 모습을 확인할 수 있었음. 

![](https://velog.velcdn.com/images/keepbini366/post/8e301c5d-1740-468c-9ce3-1944f2219d9a/image.png)
> Ski
: 스키 이미지

- Grad-CAM은 사람보다는 주변 눈 영역까지 넓게 활성화함.
- 반면 Grad-CAM++는 사람의 몸과 스키 장비가 위치한 영역을 중심으로 Heatmap을 집줗해서 활성화 함. 배경의 영향은 줄이고 실제 예측에 사용된 객체 영역을 상대적으로 더 강조하는 모습을 확인할 수 있었음.

![](https://velog.velcdn.com/images/keepbini366/post/39a2a614-6b11-40d5-ac5c-fa8a7fbd9e05/image.png)
> Banana
: 바나나 이미지

- 두 기법 모두 바나나를 중심으로 높은 활성도를 나타냈지만, 
- Grad-CAM은 바나나 일부 영역만을 넓게 활성화하는 경향을 보였고, 
- Grad-CAM++는 바나나의 곡선 형태 전체적인 shape을 더 세밀하게 강조하는 모습을 확인할 수 있었음. 

> ### Grad-CAM++는 Positive Gradient를 활용한 Weight 계산을 통해 객체의 핵심 영역을 조금 더 집중적으로 강조하는 모습을 보임. 

---
## 정량 평가

Heatmap이 시각적으로 좋아 보이는 것만으로는 해당 설명이 실제 모델 판단을 잘 반영하는지 확인하기 어려움.

이에 Grad-CAM++ 논문에서 사용한 `Faithfulness 기반 지표`를 참고해서** 두 기법을 정량적으로 비교**했음.

평가에는 자동 선별된 이미지 중 50장을 사용했음.

| 지표                        | 의미                                       | 좋은 방향   |
| ------------------------- | ---------------------------------------- | ------- |
| Average Drop              | Heatmap 영역만 남겼을 때 Confidence가 감소한 정도     | 낮을수록 좋음 |
| Increase in Confidence    | Heatmap 영역만 남겼을 때 Confidence가 증가한 이미지 비율 | 높을수록 좋음 |
| Average Masked Confidence | Heatmap 영역만 남긴 이미지의 평균 Confidence        | 높을수록 좋음 |
| Win Rate                  | 두 기법 중 더 높은 Masked Confidence를 기록한 비율    | 높을수록 좋음 |

---
### 평가지표 i) Average Drop

Average Drop은 원본 이미지의 Confidence와 Masked Image의 Confidence 차이를 측정하는 지표.

```
원본 Confidence가 높았지만
Heatmap 영역만 남긴 뒤 Confidence가 크게 감소함
→ 설명 영역에 실제 판단 근거가 충분히 포함되지 않았을 가능성
```
반대로 Confidence 감소가 작다면 Heatmap이 모델 판단에 중요한 영역을 잘 포함했다고 해석할 수 있음.

### 평가지표 ii) Increase in Confidence

Heatmap 영역만 남긴 뒤 Confidence가 원본보다 증가한 이미지의 비율.

불필요한 배경이나 방해 요소가 제거되고 핵심 영역만 남으면 모델의 Confidence가 오히려 증가할 수 있음.

```
Masked Confidence > Original Confidence
→ Increase in Confidence 발생
```

### 평가지표 iii) Win Rate

동일한 이미지에 대해 Grad-CAM과 Grad-CAM++ Masked Image의 Confidence를 비교했음.

```
Grad-CAM Masked Confidence가 높음
→ Grad-CAM 승리

Grad-CAM++ Masked Confidence가 높음
→ Grad-CAM++ 승리
```

이를 전체 평가 이미지 수로 나눠 각 기법의 Win Rate를 계산했음.

---
## 정량 평가 결과

총 50장의 이미지를 대상으로 평가한 결과는 다음과 같았음.

| 지표                        | Grad-CAM | Grad-CAM++ | 결과            |
| ------------------------- | -------: | ---------: | ------------- |
| Average Drop              |   29.67% | **22.49%** | Grad-CAM++ 우수 |
| Increase in Confidence    |   26.00% |     26.00% | 동일            |
| Average Masked Confidence |   62.82% | **68.99%** | Grad-CAM++ 우수 |
| Win Rate                  |   44.00% | **56.00%** | Grad-CAM++ 우수 |
| Win Count                 |      22장 |    **28장** | Grad-CAM++ 우수 |

---
### i) Average Drop 결과 분석

Grad-CAM의 Average Drop은 29.67%, Grad-CAM++는 22.49%로 나타났음.
```
Grad-CAM      : 29.67%
Grad-CAM++    : 22.49%
```
**Grad-CAM++가 Grad-CAM보다 약 7.18%p 낮은 Average Drop 기록**.

> = Grad-CAM++의 Heatmap 영역만 남겼을 때 원본 클래스의 Confidence가 상대적으로 더 잘 유지되었다는 의미.
> =>이번 실험에서는 Grad-CAM++가 모델의 실제 예측 근거를 조금 더 충실하게 포함한 것으로 해석할 수 있음.

---

### ii) Average Masked Confidence 결과 분석

Grad-CAM의 Average Masked Confidence는 62.82%, Grad-CAM++는 68.99%로 나타났음.
```
Grad-CAM      : 62.82%
Grad-CAM++    : 68.99%
```
**Grad-CAM++가 약 6.17%p 높은 Confidence 유지**.

> Grad-CAM++가 강조한 영역만 남긴 이미지에서도 모델이 기존 클래스를 상대적으로 확신 있게 예측했음.
> => Grad-CAM++ Heatmap이 모델 판단에 기여한 시각적 특징을 더 많이 보존했을 가능성을 보여줌.

---

### iii) Win Rate 결과 분석

총 50장의 이미지 중 Grad-CAM은 22장, Grad-CAM++는 28장에서 더 높은 Masked Confidence를 기록했음.
```
Grad-CAM      : 22장, 44%
Grad-CAM++    : 28장, 56%
```
> 차이가 압도적으로 크지는 않았지만, Grad-CAM++가 더 많은 이미지에서 우수한 Faithfulness 결과를 보였음.
> => 모든 이미지에서 Grad-CAM++가 우수하다고 단정할 수는 없지만, 전체적인 경향에서는 Grad-CAM++가 조금 더 안정적인 설명을 생성했다고 볼 수 있음.

---
### iv) Increase in Confidence 결과 분석

두 기법 모두 26%로 동일한 결과를 기록했음.

Grad-CAM      : 26%
Grad-CAM++    : 26%

이는 총 50장 중 각각 13장에서 Masked Image의 Confidence가 원본보다 증가했다는 의미임.

다만 이번 실험에서는 Binary Mask가 아니라 연속적인 Heatmap 값을 곱하는 Soft Mask를 사용했음.

따라서 Heatmap의 넓은 영역이 부분적으로 유지되었고, 두 기법의 Increase in Confidence 차이가 상대적으로 작게 나타났을 가능성이 있음.

---
## Faithfulness 시각화

정량 지표를 이미지 단위로 확인하기 위해 하단과 같은 비교 결과도 생성했음.

- Original Image
- Grad-CAM Masked Image
- Grad-CAM++ Masked Image

각 이미지 위에는 원본 클래스에 대한 Confidence를 함께 표시했음.
```
Original
88.25%

Grad-CAM Masked
61.48%

Grad-CAM++ Masked
74.32%
```

## => Soft Mask 기반 평가

Heatmap의 중요 영역만 남긴 이미지를 만들기 위해 Heatmap을 Soft Mask로 사용했음.
```
masked_image = image_rgb * heatmap_mask
```
Heatmap 값이 1에 가까운 영역은 원본에 가깝게 유지되고, 0에 가까운 영역은 검게 제거됨.
![](https://velog.velcdn.com/images/keepbini366/post/676e22d9-fd49-4fcd-bba6-fcac22f203df/image.png)

![](https://velog.velcdn.com/images/keepbini366/post/94ed9dac-1d54-4402-9774-f291d708fbe7/image.png)

![](https://velog.velcdn.com/images/keepbini366/post/26606e8c-0dfe-4c28-a416-59fb2f874fe9/image.png)

![](https://velog.velcdn.com/images/keepbini366/post/0630a6da-0239-45f5-97af-e07a2965d800/image.png)


```
중요도가 높은 영역
→ 원본 픽셀을 많이 유지

중요도가 낮은 영역
→ 픽셀 값을 어둡게 제거
```
생성된 Masked Image를 VGG16에 다시 입력하고, 원본 이미지의 Top-1 클래스에 대한 Confidence를 측정했음.

중요 영역을 제대로 설명한 Heatmap이라면 배경을 제거한 뒤에도 기존 클래스의 Confidence가 비교적 높게 유지되어야 함.
> #### => Grad-CAM++의 Average Drop이 더 낮게 나온 이유를 시각적으로 확인할 수 있었음.

> #### Heatmap이 객체의 핵심 영역을 충분히 포함하면 Masked Image에서도 원본 클래스의 Confidence가 높게 유지됨.
> #### 반대로 Heatmap이 배경이나 객체 일부에만 집중하면 Masked Image의 Confidence가 크게 감소할 수 있음.

---

## 결론
이번 프로젝트에서는 ImageNet으로 사전 학습된 VGG16을 기반으로 `Grad-CAM`과 `Grad-CAM++`를 직접 구현하고, 
`COCO 2017 Validation image`에서 두 기법의 설명 결과를 비교했음.

- **Grad-CAM**은 각 Feature Map의 Gradient를 평균해서 채널별로 하나의 Weight를 계산함. 
구현이 비교적 단순하고 Heatmap의 결과도 직관적이라는 장점이 있었음.

- **Grad-CAM++**는 각 위치의 **Positive Gradient와 Pixel별 중요도 계수를 반영**해서 Weight를 계산함. 
=> 일부 이미지에서 객체의 다양한 영역을 더 세밀하게 반영할 수 있었음.

먼저 COCO 이미지 전체를 그대로 사용하는 대신, 
**VGG16의 Top-1 Confidence가 50% 이상**인 이미지를 자동으로 선별했음. 
이를 통해 모델이 비교적 명확하게 예측한 이미지들을 대상으로 두 XAI 기법을 비교할 수 있었음.

정성적 비교에서는 **동일한 입력 이미지와 동일한 예측 클래스 기준**으로 하단 시각화 결과를 도출함.
- Original Image
- Grad-CAM Heatmap
- Grad-CAM Overlay
- Grad-CAM++ Heatmap
- Grad-CAM++ Overlay

Grad-CAM은 모델이 가장 중요하게 사용한 영역을 비교적 넓게 보여줬음.

Grad-CAM++는 Pixel별 Gradient 중요도를 추가로 반영하기 때문에, 
이미지에서 객체의 세부 영역이나 여러 활성 영역을 조금 집중해서 강조하는 모습을 보였음.

---
## 한계
**1. COCO와 ImageNet의 클래스 체계 차이**
- VGG16은 ImageNet의 1,000개 클래스로 학습된 단일 이미지 분류 모델이지만, 실험에 사용한 COCO는 80개 클래스를 포함한 객체 탐지 데이터셋임.
- 따라서 COCO Ground Truth와 VGG16의 예측 클래스가 직접적으로 일치하지 않았음.
- 이번 실험은 모델의 분류 정확도를 비교한 것이 아니라, VGG16이 결정한 동일한 예측 클래스에 대해 두 설명 기법이 Confidence를 얼마나 잘 보존하는지 평가한 것.

**2. 높은 Confidence 이미지 위주의 평가**
- 그래서 VGG16의 예측이 비교적 명확한 이미지를 사용하기 위해 Top-1 Confidence가 50% 이상인 이미지만 자동으로 선별했음.
- => 전체 COCO 이미지의 특성을 완전히 반영하지는 못했음.

**3. Soft Mask 기반 평가**
- 이번 정량 평가에서는 Heatmap 값을 원본 이미지에 그대로 곱하는 Soft Mask를 사용했음.
- Soft Mask는 활성 영역을 부드럽게 보존할 수 있지만, 중요 영역과 비중요 영역의 경계가 명확하지 않음.
- Heatmap Threshold를 적용한 Binary Mask를 사용하면 정량 결과가 달라질 수도 있음. 

**4. Faithfulness 지표 중심 평가**
- Average Drop과 Increase in Confidence는 Heatmap이 모델의 Confidence를 얼마나 잘 보존하는지 평가함.
- 하지만 Confidence가 잘 유지되었다고 해서 Heatmap이 실제 객체 위치를 정확하게 설명했다고 단정할 수는 없음.
- => 이번 평가는 설명의 Faithfulness를 중심으로 진행했고, 실제 객체 위치와의 Localization 정확도는 별도로 평가하지 않았음.

**5. 단일 모델 및 Target Layer 사용**
- 이번엔,ㄴ VGG16과 features[29]만 사용했음.
- 모델 구조나 Target Layer가 달라지면 Feature Map의 해상도와 Semantic 정보가 달라지기 때문에 Heatmap 결과도 달라질 수 있음.

---
## Future Work
**1. COCO Bounding Box 기반 Localization 평가**

COCO Annotation의 Ground Truth Bounding Box와 Heatmap의 활성 영역을 비교할 예정임.
그러면 Heatmap에 Threshold를 적용해서 활성 영역의 Bounding Box를 생성하고, Ground Truth와의 IoU를 계산할 수 있음.

```
Grad-CAM Heatmap
        ↓
Threshold 적용
        ↓
활성 영역 Bounding Box 생성
        ↓
COCO Ground Truth Bounding Box와 비교
        ↓
IoU 계산
```
이를 통해 Grad-CAM++가 Grad-CAM보다 실제 객체 위치를 더 정확하게 강조하는지 바ㅣ교 가능. 

**2. 다중 객체 이미지 중심 평가**

Grad-CAM++의 주목적 중 하나는 동일한 클래스의 객체가 여러 개 존재할 때 설명 성능을 개선하는 것.

COCO Annotation을 이용해서 다음 조건의 이미지를 자동 선별할 수 있음.

- 사람이 3명 이상 존재하는 이미지
- 자동차가 3대 이상 존재하는 이미지
- 동일한 동물이 여러 마리 존재하는 이미지
- 작은 객체가 여러 개 포함된 이미지

이런 이미지에서 Grad-CAM과 Grad-CAM++가 각각 몇 개의 객체를 활성화하는지 비교할 수 있음.
논문 내용대로 Grad-CAM++이 다중 객체 검출을 뛰어나게 잘 하는지 확인할 수 있는 것. 

3. Binary Mask 및 Threshold 비교

현재 사용한 Soft Mask 외에도 여러 Threshold 조건을 적용할 수 있음.

- Soft Mask
- Binary Mask, Threshold = 0.3
- Binary Mask, Threshold = 0.5
- Binary Mask, Threshold = 0.7
- Top 10% 중요 영역
- Top 20% 중요 영역

Mask 방식에 따른 Average Drop과 Increase in Confidence 변화를 비교하면 평가 결과의 안정성을 확인할 수 있음.


**5. 다른 CNN 모델과 비교**
VGG16 말고도 다음 모델을 적용할 수 있음.
- ResNet50
- DenseNet121
- MobileNetV3
- EfficientNet
- ConvNeXt 등

모델별로 구조와 마지막 Feature Map의 해상도가 다르기 때문에, Grad-CAM과 Grad-CAM++의 결과도 달라질 수 있음.

특히 VGG16과 ResNet50을 비교하면 단순한 Sequential CNN과 Residual Connection을 사용하는 CNN에서 XAI 결과가 어떻게 달라지는지 확인할 수 있음.

**6. 오분류 이미지 분석**
이번 프로젝트에서는 오분류 이미지 분석을 따로 하지는 않았음. 
기존의 경우, 모델이 잘못 예측한 이미지에서도 Heatmap을 생성해서 오분류 원인을 분석할 수 있음.
```
실제 객체
→ Dog

모델 예측
→ Wolf

Heatmap 분석
→ 귀, 털, 배경의 눈을 강하게 활성화
```
=> Grad-CAM과 Grad-CAM++가 정확한 예측을 설명하는 기능뿐 아니라, 
모델의 실패 원인을 분석하는 데에도 활용될 수 있는지 확인할 수 있음. 
