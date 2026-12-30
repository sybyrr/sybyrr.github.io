---
title: "[논문 리뷰] DINO : 정말 이렇게 해도 학습이 된다니까?"
date: 2026-04-02T23:50:04+09:00
categories: ["논문 리뷰"]
tags: []
summary: "ViT에서는 computer vision 분야에서 transformer의 가능성을 보여주었습니다. 다만, 기존 convnet을 완전하게 대체하기에는 약간 부족한 감이 있습니다. 일단 연산량이 많고, 또 data를 많이 먹여야 convnet을 뛰어넘을 수 있습니다. DINO에서는…"
canonicalURL: "https://velog.io/@sybyrr/논문-리뷰-DINO-정말-이렇게-해도-학습이-된다니까"
---

>해당 내용은 'Emerging Properties in Self-Supervised Vision Transformers (ICCV 2021)' 논문 및 [유튜브 영상](https://www.youtube.com/watch?v=1ZIJ91nB728&t)을 기반으로 작성되었습니다.

## 1. Motivation

ViT에서는 computer vision 분야에서 transformer의 가능성을 보여주었습니다. 다만, 기존 convnet을 완전하게 대체하기에는 약간 부족한 감이 있습니다. 일단 연산량이 많고, 또 data를 많이 먹여야 convnet을 뛰어넘을 수 있습니다.

DINO에서는 NLP에서 transformer가 거둔 가장 큰 성공 중 하나가 바로 self-supervised learning으로 pretrain된 BERT, GPT 모델이라는 점에 주목합니다. Self-supervised learning은 label 없이 data만으로 data 자체의 패턴을 학습하는 방식입니다. GPT에서 Next Token Prediction으로 SSL을 했듯이, Image에서도 SSL을 적용하려는 것입니다.

그렇다면 이미지 자체의 구조를 학습할 수 있는 task가 필요합니다. 그래서 GPT처럼 NTP를 이미지에 적용하려고 봤더니, 두 가지 문제가 있습니다.

- 이미지는 자연어처럼 1차원으로 나열되어 있지 않다.
- 이미지는 자연어와 달리 의미 없는 부분이 너무 많다.

이미지는 2차원으로 되어 있습니다. 여러 개의 패치로 나눈다고 해도, 첫 번째 행의 마지막 패치와 두 번째 행의 첫 번째 패치가 이어진다고 보기에는 좀 어색합니다. 

<p align="center">
  <img src="01.png" width="300">
</p>

또, 사진을 패치 단위로 보면 단어처럼 유기적으로 연결되는 부분이 있다기보다는 어디에서 나왔는지도 모를 의미 없는 부분이 상당히 많습니다.

이전에도 BYOL, SimCLR, MoCo 등 이미지에 대한 전반적인 이해를 SSL을 통해 모델에 주입시키려는 노력이 있었지만, DINO는 다른 아키텍처와 비교해 훨씬 직관적이고 단순한 구조로 SSL에 성공합니다. 특히 ViT와의 시너지가 엄청납니다.

---

## 2. Approach

### Overall Structure

> Self-**DI**stilation with **NO** Labels

![](02.png)

이름처럼 DINO는 distilation을 통해 성장합니다. 즉 student network가 본인보다 더 좋은 성능을 가진 teacher network의 output vector를 정답으로 생각하고 학습합니다. 

$$
P_s(x)^{(i)} = \frac{\exp(g_{\theta_s}(x)^{(i)} / \tau_s)}{\sum_{k=1}^{K} \exp(g_{\theta_s}(x)^{(k)} / \tau_s)}
$$

위 수식이 student model의 output 성분 중 하나인데요, 참고로 $\tau_s$는 temperature라고 부르고, output distribution의 sharpness를 결정합니다. $\tau_s$가 커질수록 distribution은 flat해지고, 작을수록 sharp해집니다.

어쨌든 주어진 teacher network에 대해, student network는 cross entropy loss를 최소화시키는 방향으로 학습하며 분포의 차이를 줄이려고 노력합니다. 

### Teacher Network (Momentum Encoder)

Student model은 teacher model의 output이 label 역할을 하니까, '학습'이 가능합니다. 다만, teacher model의 성능에 따라 student 성능의 상한이 결정됩니다. 따라서 teacher model은 적어도 student model보다는 성능이 좋아야 합니다.

Teacher model은 student model처럼 label이 주어져 있는 것이 아니니, '학습'할 수는 없습니다. 그렇다면 teacher model은 어떻게 student model보다 더 좋은 성능을 가지고 있을까요?

이때 등장하는 개념이 Exponential Moving Average(EMA)입니다. EMA 모델은 지금까지 모델의 past iteration들의 앙상블 모델이나 다름 없습니다. 웬만해서는 성능이 더 좋을 수밖에 없죠. 

$$
\theta_t \leftarrow \lambda \theta_t + (1 - \lambda) \theta_s
$$

$\lambda$는 0.996에서 1 사이의 값입니다. EMA는 이렇게 student network를 조금씩 반영하면서 teacher network를 수정하므로, '학습'을 하지 않으면서도 원래 모델보다 더 좋은 모델을 만듭니다. 그래서 'momentum encoder'라고도 부릅니다.

<p align="center">
  <img src="03.png" width="450">
</p>

EMA model은 자기 자신보다 더 똑똑하니까, EMA 모델을 보고 학습하면 원래 모델은 더 똑똑해집니다. 동시에 똑똑해진 원래 모델을 바탕으로 EMA 모델도 업데이트하면서 조금 더 똑똑해질 것이고요. 이 과정을 계속 반복하면서 스스로 개선한다면, 좋은 모델을 만들 수 있다는 발상이에요.

<p align="center">
  <img src="04.png" width="300">
</p>

놀라운 점은, 이렇게 기괴한 방식으로 학습을 시키니까 teacher model과 student model의 architecture가 완전히 똑같습니다. 

### Avoiding Collapse

당연히 위의 방식만으로 학습시키면 collapse가 발생합니다. 모델이 진짜 데이터의 구조를 학습하는 게 아니라 요행으로 loss만 줄이는 아주 나쁜 습관이 생기는 거죠.

Collapse에는 대표적으로 두 가지가 있습니다.

1. 특정 출력에 쏠리는 현상 -> Centering으로 해결!
2. 분포가 uniform이 되는 현상 -> Sharpening으로 해결!

DINO는 두 가지 collapse를 각각에 대응되는 단 두 개의 기술로 해결해버립니다.

#### Centering

만약 student model이 과거부터 지금까지 어떤 입력이 주어지든 항상 같은 class에 높은 확률을 부여하면 어떨까요? 

EMA 모델은 student model을 통해 만들어지므로, 당연히 둘의 출력은 똑같아질 것이고, 결론적으로 loss는 매우 작아집니다. 하지만 모델이 배운 건 없죠.

그래서 DINO는 teacher network의 logit vector를 자기 자신의 평균 벡터로 빼줍니다.

<p align="center">
  <img src="05.png" width="300">
</p>

정확히는, 이 평균 벡터를 EMA로 업데이트해서 빼줍니다.

$$
c \leftarrow mc + (1 - m) \frac{1}{B} \sum_{i=1}^{B} g_{\theta_t}(x_i)
$$

이렇게 하면 student network의 출력이 한쪽으로 쏠려도 teacher network의 분포는 퍼지니까 student network에게 좋은 방향성을 제시합니다.

Centering은 현재 batch에 대해 단순히 평균만을 계산하므로, 단순하지만 어떤 batch 크기에서든 잘 동작합니다. 

#### Sharpening

이번에는 student vector가 항상 같은 output을 내뱉기는 하는데, 분포가 매우 균일하면 어떨까요?

Teacher network는 student network의 복사본이므로, loss가 매우 작아지지만 이번에도 이미지의 특성을 이해했다고 볼 수는 없습니다. 심지어 centering을 사용하게 되면 분포가 퍼지니까, 이런 현상을 더 부추기게 됩니다. 

Sharpening은 이걸 해결하기 위해 위에서 봤던 $\tau$를 사용합니다.

$$
P_s(x)^{(i)} = \frac{\exp(g_{\theta_s}(x)^{(i)} / \tau_s)}{\sum_{k=1}^{K} \exp(g_{\theta_s}(x)^{(k)} / \tau_s)}
$$

$\tau$가 1보다 작아질수록 output 분포가 뾰족해진다고 했죠. Student network에서는 0.1정도의 $\tau$값을, teacher network에서는 0.04에서 0.07 사이의 값을 사용합니다. Teacher의 temperature가 더 작으므로 분포가 student에 비해 뾰족해지고, student는 이걸 보고 학습하니까 class를 구별할 줄 알게 되죠. 이 낮은 temperature가 sharpening입니다.

정리해보자면, centering과 sharpening은 teacher network의 output vector를 더 좋은 target으로 만들어줌으로써 student network가 잘 보고 따라할 수 있도록 해줍니다. 

DINO는 단순히 두 개를 적절히 조합하는 것만으로도 collapse를 방지하기 때문에 연산을 많이 잡아먹던 Batch Normalization과 같은 기술이 필요 없습니다. 

![](06.png)

오른쪽 그림에서처럼 두 분포 사이의 KL divergence가 계속해서 0을 유지하면 collapse되었다는 것을 의미합니다.

왼쪽 그림에서, centering만 적용하면 distribution이 uniform해져서 entropy가 큰 상태를 유지하는 collapse가 발생함을 알 수 있습니다. 반면에 sharpening만 적용하면 한쪽으로만 예측값이 쏠려서 entropy가 0으로 수렴해 collapse가 발생합니다. 두 방법 모두를 적용해야 비로소 정상적으로 두 효과가 상호보완되며 안정적으로 학습되죠. 




### Multi-Crop

DINO에서는 student network가 더 풍부한 feature을 학습하도록 만들기 위해 multi-crop 기술을 사용합니다.

Multi-crop은 일종의 augmentation인데, 이미지를 모델에 주입하기 전에 여러 개의 global view와 local view를 생성합니다. Global view를 만들기 위해서는 큰 크기로 자르고(224x224), local view를 만들기 위해서는 작게 자릅니다(96x96).

![](07.png)

이때 teacher는 global view만 받고, student는 global을 받을 때도, local을 받을 때도 있습니다. 즉 student는 상대적으로 정보가 적은 local view만 보고도 global view를 보고 만들어낸 teacher의 output과 동일한 수준의 vector를 만들어야 하죠. 이걸 local-to-global correspondence라고 합니다.

### Pseudocode

<p align="center">
  <img src="08.png" width="500">
</p>

이제 DINO의 수도코드를 이해할 수 있습니다. 

1. Teacher와 student는 같은 parameter로 시작한다.
2. 이미지 x를 서로 다른 view(x1, x2)로 augment하여 각각 student와 teacher에 집어넣는다. 여기서는 둘 다 global view이다.
3. Teacher가 x1을 본 출력(t1)으로 student가 x2를 본 출력(s2)을 학습시키고, 반대로 teacher가 x2를 본 출력(t2)으로 student가 x1을 본 출력(s1)을 학습시킨다. 같은 뷰끼리 매칭하지 않는 이유는, 단순히 자기 자신을 복사하지 않도록 하기 위함이다. 
4. Student만 gradient로 업데이트하고, teacher는 student 가중치의 EMA로 업데이트한다. Centering을 위한 c도 현재 batch의 teacher 출력 평균을 반영하여 EMA로 업데이트한다.
5. Student 출력은 높은 temperature와 함께 softmax를 적용하고, teacher 출력은 먼저 C를 빼서 centering한 다음, 낮은 temperature로 softmax를 적용하여 sharpening한다. 최종적으로 이 두 분포 사이의 cross-entropy를 계산한다.

![](09.png)



---

## 3. Results

논문에서는 feature map이 범용적으로 작용함을 명시적으로 드러내기 위해 주로 fine-tuning이 아닌 k-NN으로 성능을 평가합니다. k-NN이란 train set의 feature와 test set의 feature을 비교해 가장 비슷한 k개의 이웃들이 투표 후 label을 지정하는 방식입니다.

![](10.png)

![](11.png)

![](12.png)

보시다시피 image classification, image retrieval, copy detection의 여러 가지 분야에서 잘 작동할 뿐 아니라 기존의 SSL 기법의 성능을 넘어서고, 심지어는 supervised learning으로 학습된 모델도 능가하는 모습을 보입니다. 특히 ViT를 썼을 때는 k-NN만으로 linear classifier과 비슷한 수준의 성능을 보였습니다.

신기한 점은 table2에서, parameter을 전혀 추가하지 않았음에도 ViT에서 쓰는 patch가 작을 때 성능이 꽤나 좋아진다는 점입니다.

![](13.png)

나아가 video instance segmentation에서도 매우 좋은 모습을 보였습니다. DINO는 이미지 수준의 표현을 학습하도록 설계된 모델임에도, 출력 패치 토큰이 공간 정보를 잘 보존하고 있어서 dense task에서도 경쟁력이 있다고 합니다.

---

DINO의 backbone으로 ViT를 썼더니, attention map에서 신기한 점을 발견했습니다. 

![](14.png)

명시적으로 label을 지정하지 않았음에도, 마치 사람이 이미지를 구별할 때처럼 main object의 layout을 구분해냈습니다. k-NN으로도 좋은 성능을 냈던 이유가 드러나네요. ImageNet을 이용해 지도학습으로 pretrain된 모델과 비교해보면 차이가 더 명확합니다.

![](15.png)

Supervised model은 밝기가 뒤죽박죽이고 물체가 섞여 있는 상황에서 물체를 잘 구별하지 못합니다. 반면 DINO는 물체를 상당히 뚜렷하게 구분해내죠.


## 4. Conclusion

정리하자면, DINO는 아키텍처 부분에서도 엄청난 발전을 이루었지만, 이외에도 다음과 같은 발견을 소개했습니다.

- DINO의 backbone으로 ViT를 사용하면 feature가 object boundary를 잘 잡아낸다.
- 많은 task에서 fine-tuning이나 linear classifier, data augmentation 없이도 k-NN만으로 좋은 성능을 보인다.
