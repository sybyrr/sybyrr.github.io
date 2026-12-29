---
title: "[논문 리뷰] ViT : Vision도 트랜스포머가 쓰고 싶다."
date: 2026-03-12T02:25:29+09:00
categories: ["논문 리뷰"]
tags: []
summary: "NLP 분야에 커다란 파장을 불러온 Transformer 구조는 Vision 분야에서 제대로 사용되지 못했고, ResNet이 여전히 SOTA로 군림했습니다. 이 논문은 CNN 대신 transformer 구조만 사용한 ViT 모델로 image classification을 수행하여…"
canonicalURL: "https://velog.io/@sybyrr/논문-리뷰-CV도-트랜스포머가-쓰고-싶다"
---

> 해당 내용은 'An Image is Worth 16X16 Words:
Transformers for Image Recognition at Scale (ICLR 2021)' 논문을 기반으로 작성되었습니다.

NLP 분야에 커다란 파장을 불러온 Transformer 구조는 Vision 분야에서 제대로 사용되지 못했고, ResNet이 여전히 SOTA로 군림했습니다. 이 논문은 **CNN 대신 transformer 구조만 사용한 ViT 모델**로 image classification을 수행하여 새로운 SOTA를 달성했습니다.

![](01.png)

---

### 1. Motivation

Transformer 논문이 등장하고, vision 분야에 이를 적용하려는 시도가 많았습니다. 하지만 이미지에 attention을 적용하려면, 이미지의 각 픽셀들이 다른 모든 픽셀을 attend해야 합니다. 이러면 고해상도의 이미지에서 연산량이 상상을 초월하게 되니, 이를 근사할 만한 방법론이 필요했습니다.

따라서 이미지의 일부 구역끼리 self-attention을 적용하는 local attention이나 특정 축을 따라서만 attention을 수행하는 방법 등이 제안되었는데, 이렇게 특수한 패턴을 따르는 구조는 GPU 구조상에서 not scalable하다고 합니다.

**ViT는 이미지를 적당한 크기로 잘라서 연산량 문제를 해결하고, GPU 등 하드웨어와 잘 맞는 기존의 transformer 구조를 유지함으로써 한계를 넘어섰습니다.**

---

### 2. Method

![](02.png)

ViT의 forward pass는 단순합니다.

1. Image를 16x16의 패치들로 쪼갠다.
2. 패치 내의 모든 픽셀들을 한 줄로 이어붙여 1차원 벡터로 만든다. (채널끼리 concat)
3. Linear projection을 하여 일정한 크기의 벡터로 만들어준다. 
4. Class token을 sequence의 맨 앞에 추가한 뒤, 모든 token에 position embedding을 더해준다. -> token처럼 사용
5. Transformer encoder을 통과시킨다.
6. Class token의 값을 classification head에 통과시켜 output을 출력한다.

이때 linear projection 및 position embedding은 학습 가능합니다. 

Position embedding은 2D 정보가 아닌 1D 정보를 제공하도록 구성되었습니다. 즉, 패치의 순서만 주어지고 '어떤 패치가 다른 패치의 위/아래에 있다' 등의 2차원적인 정보는 전혀 제공되지 않았습니다.

Transformer encoder 구조는 기존 논문과 조금 다릅니다. 자세히 보면, normalization이 attention과 MLP layer 이전에 수행되죠. 이런 PreNorm 구조는 2017년에 transformer 논문이 나온 이후 수행된 연구의 산물입니다. 


#### Inductive bias

저자들은 CNN과 ViT의 차이점으로 inductive bias의 유무를 꼽습니다. Attention은 전역적으로 모든 token들과 상호작용할 수 있지만, **CNN은 locality와 translation equivariance라는 inductive bias를 가지죠.** 애초에 CNN이 이미지 처리에 걸맞게 구성된 탓입니다.

이후에 설명하겠지만, 이런 inductive bias로 인해 적은 양의 data에서는 CNN의 성능에 미치지 못합니다. 만약 inductive bias의 이점을 누리고 싶다면 CNN으로 추출된 feature map을 원본 이미지처럼 ViT 구조에 적용하면 된다고 합니다.

#### Fine-tuning

Pretrain된 ViT를 fine-tune할 때는, prediction head를 downstream task에 맞게 갈아끼운 후 다시 학습합니다.

#### Higher Resolution

이미지의 해상도(픽셀 개수)가 달라진다고 해도, 처음부터 사용한 패치의 크기는 16x16으로 변하지 않습니다. 즉, **해상도가 달라지면 생성되는 sequence의 길이가 달라지죠.**

예를 들어 pretrain 당시에 224x224의 이미지로 14x14=196개의 패치가 생성되었는데, fine-tuning에서 384x384의 이미지를 처리해야 한다고 합시다. 그러면 24x24=576개의 패치가 생성됩니다. 

Transformer encoder는 가변적인 sequence 길이를 처리할 수 있으니 문제 없지만, positional encoding은 이미 196개의 embedding vector만 학습해 두었습니다. 576개의 token을 구분하기에는 턱없이 부족하죠.

그래서 다음과 같은 과정을 통해 원래 학습된 196개의 embedding vector을 활용하여 576개로 늘립니다.

1. 크기가 196인 embedding vector을 원래 이미지 모양에 맞게 2D 구조(14x14)로 재구성한다.
2. 24x24 grid로 resize한 후, **사이사이 빈 값들은 기존의 값끼리 interpolate한다.**
3. 576개의 embedding을 다시 1D로 flatten한다.

이 방법으로 pretrained model의 위치 정보를 그대로 유지하면서 다양한 해상도의 이미지를 처리할 수 있습니다.

흥미로운 점은, 이렇게 2D로 재구성하는 순간 이미지의 2D 구조를 명시적으로 활용한 것이기 때문에 inductive bias가 들어간다는 겁니다. ViT 전체를 통틀어 거의 유일하게 inductive bias를 사용하는 순간이라고 하네요.

### 3. Experiments

#### Comparison with SOTA

![](03.png)

위 표에서 볼 수 있듯이, **ViT가 baseline model을 모든 task에서 능가하는 모습을 보입니다.** 뿐만 아니라, 가장 마지막 행(TPUv3-core-days)은 pretrain에 사용한 컴퓨팅 비용을 의미하는데, **다른 모델들보다 훨씬 적은 비용을 사용했음을 알 수 있습니다.**

#### Pre-training data

<p align="center">
  <img src="04.png" width="350">
</p>

위 그림은 데이터셋의 크기를 키워가며 성능을 측정한 실험 결과입니다. ImageNet같은 작은 데이터셋에서는 ViT 모델이 기존 ResNet에 밀립니다. 나아가, ViT-large 모델이 ViT-base 모델보다 성능이 떨어지는 모습을 보입니다. Regularization을 적용했는데도요.

하지만 **train data의 크기를 키워감에 따라 ViT-large 모델이 다른 모든 모델들을 능가하는 성능을 보입니다**. 위에 설명했듯이 Inductive bias가 없어짐에 따라 이미지의 기본적인 구조를 익히는 데에 더 많은 데이터가 필요하다고 해석할 수 있겠습니다. 


#### Scaling study

![](05.png)

저자들은 연산량도 함께 비교했는데, ViT 기반 모델이 ResNet 기반 모델보다 2배에서 4배 정도 더 적은 연산량으로 동일한 성능을 달성 가능하다고 말합니다. 

또 CNN의 feature map을 ViT에 적용한 hybrid 모델이 적은 연산량에서 더 좋은 성능을 보이지만, 모델의 크기를 키우고 연산량을 늘릴수록 그 차이가 미미해집니다. 즉, 스케일이 커질수록 CNN 구조를 완전히 버린 transformer 구조만으로 충분합니다.

가장 중요한 점은, 모델 크기를 키우다 보면 어느 순간 성능이 더 이상 오르지 않는 다른 딥러닝 모델들과 달리, ViT는 실험 범위 내에서 성능이 정체되지 않고 계속해서 좋아지는 특성을 보인다는 겁니다!

#### Vision Transformer's capability

ViT는 이미지에 대한 inductive bias를 사용하지 않습니다. 즉, CNN은 애초에 가까운 픽셀들부터 보도록 설계된 반면, transformer는 처음부터 global한 정보를 볼 수 있습니다. 그럼에도 불구하고 ViT는 알아서 시각적인 정보를 습득합니다. 

이 사실을 확인하기 위해 저자들은 pretrained model의 내부를 시각화했습니다.

![](06.png)

- 가장 왼쪽은 이미지 패치를 1D vector로 만들 때 곱해지는 linear projection layer의 가중치를 시각화한 것인데, 그림에서 볼 수 있듯이 다양한 방향의 선이나 색깔 등을 잡아내는 형태로 학습되어 있었습니다. 마치 CNN의 feature map처럼요.

- 가운데는 positional embedding을 시각화한 것인데, 앞서 말한 것처럼 1D 정보만 제공했음에도 같은 행, 열에 있는 패치들끼리 유사한 형태를 보입니다. 2D 정보를 알아서 학습했다는 거죠.

- 오른쪽은 transformer의 layer 깊이에 따른 receptive field(attention distance)를 표현한 것입니다. 
얕은 layer에서 어떤 attention head는 CNN처럼 가까운 pixel들만 attend하고, 어떤 head는 멀리 있는 pixel들도 attend합니다. 
다만 layer가 깊어질수록, 모든 attention head가 이미지 전체를 global하게 참고하며 classification에 도움이 될 만한 부분만 직접적으로 attend합니다. 
Inductive bias가 없음에도 CNN의 행동을 따라할 수 있고, 처음부터 global한 정보를 참고할 수 있는 transformer의 장점을 활용한 것입니다.


![](07.png)

위 그림은 class token이 classification을 할 때 어떤 부분을 참고한 것인지 시각화한 그림인데, 대부분 객체에 집중하는 모습을 보입니다.

### 4. Conclusion

이렇게 transformer을 vision 분야에 적용한 vision transformer 구조를 알아보았습니다. ViT는 많은 데이터로 학습된다면 기존 CNN을 성능과 효율성 측면에서 넘어선다는 장점이 있습니다. 또 학습 데이터셋이 커지면 커질수록 성능이 우상향합니다. 

Vision 관련 모델들을 더 많이 정리해볼 예정입니다.
