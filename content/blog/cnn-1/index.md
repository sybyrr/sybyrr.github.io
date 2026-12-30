---
title: "[딥러닝] The Challenge That Changed AI Forever (CNN 1)"
date: 2026-01-14T22:06:21+09:00
categories: ["딥러닝"]
tags: []
summary: "'세이지 앤 버터'라는 파스타집에 가봤는데 참 맛있었습니다. ImageNet은 시각적인 오브젝트들로 구성된 대규모 데이터베이스입니다. 약 1,420만 개의 이미지와 20,000개 이상의 카테고리 분류를 제공하고 있습니다. 2010년부터 2017년까지, 매년 ImageNet Large…"
canonicalURL: "https://velog.io/@sybyrr/딥러닝-The-Challenge-That-Changed-AI-Forever"
---

'세이지 앤 버터'라는 파스타집에 가봤는데 참 맛있었습니다.


> 해당 내용은 고려대학교 이상민 교수님의 COSE474 딥러닝 수업 및 Stanford CS231N을 기반으로 작성되었습니다.

# CNN - Image Classification

ImageNet은 시각적인 오브젝트들로 구성된 대규모 데이터베이스입니다. 약 1,420만 개의 이미지와 20,000개 이상의 카테고리 분류를 제공하고 있습니다.

2010년부터 2017년까지, 매년 ImageNet Large Scale Visual Recognition Challenge(ILSVRC)라는 챌린지를 개최했습니다. ImageNet 데이터셋에 있는 이미지들을 분류하며 가장 낮은 오류율을 기록한 모델이 우승하는 방식이었는데, 여기서 CNN을 활용한 모델이 압도적인 성능을 보이기 시작하며 AI 산업을 뒤흔들었습니다. 딥러닝이 오늘날에 이렇게까지 관심을 끌게 만든 시작이라고 봐도 무방해요.

![](01.png)

세로축은 오류율입니다. 참고로 2012년의 AlexNet이 여기서 우승을 차지한 첫 딥러닝 모델인데, 이전 모델에 비해 오류율을 압도적으로 줄였음을 알 수 있죠. 

이번 포스트에서는 먼저 CNN의 구성 요소들을 설명한 다음, 다음 포스트에서 Computer Vision의 가장 기본적인 task인 Image Classification을 위해 이 구성 요소들을 이어붙인 여러 가지 CNN 모델을 간략하게 소개하고, 자세하게 뜯어볼 만한 모델은 [논문 리뷰] 탭에 정리해두겠습니다. 

## What is CNN?

CNN(Convolutional Neural Networks)은 이미지 인식 및 처리를 위해 개발되었습니다. 

이전의 이미지 패턴 인식에서 사용되는 모델은, human supervision으로 feature을 직접 뽑아낸 뒤에 FC layer을 통과시켰습니다. 즉, 모델의 구조보다는 feature을 어떻게 뽑아내느냐가 가장 중요한 포인트였죠. 

그런데 이 feature들로만 학습을 하는 것이 아니라, feature extractor부터 classifier까지 한 번에 학습하는 end-to-end learning을 하고 싶다는 생각을 하게 되었습니다. 아무래도 컴퓨터가 직접 데이터를 보고 판단하는 것이 인간보다는 나을 테니까요(그리고 실제로 이 말이 맞았죠).

그러면 가장 간단하게 생각할 수 있는 모델이 바로 이미지를 direct하게 Fully connected layer에 집어넣어 모든 input이 모든 output에 영향을 주도록 하는 것인데요, 여기에 중요한 두 가지 문제가 있었습니다. 

<p align="center">
  <img src="02.png" width="200">
</p>

**1) 파라미터 개수가 너무나도 많아진다.**
- 아무래도 FC layer의 파라미터 개수는 (input value 개수)x(output value 개수)로 결정되니까..

**2) Spatial information을 무시한다. -> locality, translation invariance**

- locality : 이미지는 보통 가까이 있는 pixel들끼리 연관이 있으나, 바로 FC layer에 태우게 되면 이 부분을 무시합니다.

<p align="center">
  <img src="03.png" width="600">
</p>

- Translation invariance : 똑같은 물체의 이미지도, 위치가 조금만 바뀌면 FC layer에서 아예 다른 vector로 들어갑니다. 

![](04.png)

이에 대안으로 제시된 것이 바로 CNN입니다. 기본적인 CNN 모델은 convolution layer, pooling layer을 번갈아 거친 후 FC layer을 통과합니다. 이중에서 CNN의 가장 핵심적인 포인트인 convolution layer과 pooling layer을 살펴보죠. 

![](05.png)

### 1. Convolutional layer

Conv layer은 feature extractor 부분을 담당합니다. 처음에 언급했던, 단순히 FC layer에 전체 image를 태우는 것과 다른 점은, **한 번에 이미지 전체를 보는 게 아니라, 'filter(kernel)'을 이용해 이미지의 일정 부분씩만 본다는 겁니다**. 그리고 그걸 여러 번 수행함으로써 전체 이미지를 보게 되죠. 

즉, 32x32x3 (width x hight x depth(R,G,B)) 크기의 이미지를 한 줄(벡터)로 단순히 풀어버리는 것이 아니라, 그냥 3D 구조를 유지합니다. 그리고, 5x5x3 크기의 'filter'을 이미지 전체에 걸쳐 훑습니다. 각 filter는 이미지에 겹쳐진 채 내적을 수행한 뒤, 1개의 숫자를 내뱉습니다. 

![](06.png)

계산 과정은 아래 그림이 가장 직관적이라 구글링해서 가지고 왔습니다.

![](07.png)

Filter는 input image의 channel(depth)와 같은 channel 크기를 가지고 있어야 함에 주의하세요(이미지와 완전히 겹쳐야 하니까요!). 이렇게 연산을 수행하고 나면, 28x28x3 크기의 배열이 나오는 것이 직관적이죠? 하지만 conv layer에서는 모든 채널의 결과값을 더해서, 하나의 **2D 평면**으로 만들어줍니다. 
즉, **5x5x3 filter 하나가 input의 전체 channel을 요약한 1개의 output channel을 생성**하게 되는 것이죠. 

![](08.png)

하지만 이미지의 다양한 특성을 잡아내기 위해서는, 같은 이미지에 서로 다른 filter을 적용해주는 것이 맞겠죠? 6개의 서로 다른 filter을 적용했다고 칩시다. 그럼 아래 그림과 같이 28x28x6의 output image가 나올 거에요. Filter의 개수가 output image의 channel을 결정한다는 사실을 여기서 이해하고 넘어가야 합니다.

![](09.png)

물론, linear layer와 마찬가지로 bias vector을 추가해줍니다. Bias vector는 각 filter마다 하나의 scalar 값으로 이루어져 있으니, 크기는 6입니다. Bias vector는 이미지 내부의 값만 이동시키고, size에는 영향을 주지 않습니다.

![](10.png)

여러 개의 filter을 적용한다는 건 무슨 뜻일까요? 결론부터 말하자면, 각 filter는 이미지의 서로 다른 특성을 나타내게 됩니다. 예를 들자면, 어떤 filter는 수직 직선을 표현할 수도, 곡선 부분을 표현할 수도, 어떤 색깔을 표현할 수도 있겠죠. 

여기서 중요한 점은, 각각의 filter가 무엇을 표현하게 될지는 **인간이 직접 정해주는 것이 아닙니다.** 대신, filter 내부의 값들을 서로 다른 값들로 initialize해주죠. 학습이 진행됨에 따라, 이 값들은 gradient descent를 통해 loss를 줄이는 방향으로 변화합니다. filter 내부의 숫자들과 bias vector가 바로 우리의 parameter입니다! CNN에서는 feature extractor도 gradient descent로 '학습'한다는 점을 기억하세요. 

정리하자면, feed forward 과정에서는 이미 주어진 값의 filter들로 이미지를 훑으며 activation map들을 생성합니다. 그리고 backpropagation 과정에서는 loss를 계산한 후, 이 filter 값들을 업데이트하는 거죠. 이때 gradient는 filter 내부의 값이 아주 조금 움직일 때, loss가 얼마나 변하는지입니다. 매 step마다, loss가 줄어드는 방향으로 값들이 조금씩 변합니다.

지금까지 설명한 conv layer들을 쌓으면 convnet이 됩니다.

![](11.png)

자 그런데 여기에 문제점이 있습니다. Convolution은 내적으로 계산되는데, 이러면 비선형성이 없는 거죠. linear operation을 백날 해봤자 표현력은 전혀 증가하지 않습니다. 그래서 activation function을 추가해줄게요.

![](12.png)

### 2. Convolution : Spatial Dimensions

이번에는 7x7 이미지에 3x3 filter을 적용해봅시다. 그럼 output 이미지는 5x5임을 쉽게 알 수 있죠. 아래 이미지에 일반화 공식도 적어두었습니다. 

<p align="center">
  <img src="13.png" width="500">
</p>

그런데, 이렇게 계속 conv layer을 쌓다 보면 feature map이 계속해서 줄어들지 않을까요? '딥'러닝에서 더 깊은 network를 형성하기 위해서는, padding이라는 기법이 사용됩니다. 

<p align="center">
  <img src="14.png" width="500">
</p>
  
이렇게 가장자리에 가상의 값을 채워넣는 것을 padding이라고 합니다. 이러면 spatial dimension을 너무 줄이지 않고도 더 깊은 layer을 효과적으로 쌓을 수 있겠죠? padding 적용시, output의 spatial dimension은 (W-K+1+2P)가 됩니다.

만약 padding만 적용하면, layer 개수에 따라 선형적으로 크기가 줄어들겠죠? 우리는 이런 것을 원하지 않습니다. 원하는 단계에서 원하는 만큼 size가 줄어들었으면 좋겠어요. 이걸 위해서는 stride를 사용합니다.


<p align="center">
  <img src="15.png" width="500">
</p>

Stride는 이름처럼, filter가 이미지를 훑을 때의 보폭을 의미합니다. Stride가 커질수록 이미지 내에서 건너뛰는 부분이 많아질 거에요. Downsample하는 하나의 방식이라고 이해하시면 좋습니다. 

이제 output size를 계산하는 완성된 공식을 알아봅시다.

<p align="center">
  <img src="16.png" width="500">
</p>

아래는 summary입니다. 

![](17.png)


### 3. Pooling layer

이제 pooling layer을 살펴봅시다. 이건 훨씬 간단한데요, 사실 layer 차원에서 적은 비용으로 downsample하는 하나의 방식입니다. 학습 가능한 파라미터를 하나도 소요하지 않는다는 점이 중요해요. 이렇게 downsample을 굳이 여러 번 하는 이유는 receptive field를 넓히기 위해서인데, 이건 VGGNet에서 자세히 알아봅시다. 

Pooling을 수행하는 방법은 Max pooling, Average pooling의 두 가지가 있습니다. 

![](18.png)

Pooling은 Spatial dimension만 바꾸는 작업이므로, channel 개수를 변화시키지 않고, **똑같은 이미지가 평행이동되더라도 똑같은 output을 내뱉게 됩니다**.

이때 Average Pooling은 linear operator이기 때문에 비선형성을 줄 수 없고, Max pooling은 비선형성을 추가해줄 수 있습니다.

아래는 summary입니다.

![](19.png)

### 4. Convolution & Pooling

#### Translation Equivariance

앞서 우리는 이미지 내부의 content가 어디에 있는지와는 상관없이, 그 content가 무엇이냐에만 집중하는 network를 만들고 싶다고 했습니다. 흥미롭게도, convolution과 pooling을 이용한 CNN은 이러한 translation equivariance를 유지하게 됩니다. 

![](20.png)

#### Number of Parameters

32x32x3 이미지를 32x32x6의 feature map으로 만들고 싶다고 합시다. (Bias 고려 X)

- 만약 FC layer을 적용한다면, 파라미터 개수는 32x32x3x32x32x6으로 약 188만개 정도가 됩니다.
- 만약 3x3 Conv layer 및 Pooling layer을 적용한다면, 파라미터 개수는 3x3x3x6으로 132개가 됩니다. Conv layer에서는 filter 내부의 값들이 parameter라고 했고, Pooling layer은 파라미터를 전혀 사용하지 않죠?

이렇게 우리는 이미지를 처리할 때 FC layer의 단점을 CNN으로 극복할 수 있습니다.

요즘은 Transformer라는 획기적인 모델이 등장하며 CNN의 위상이 예전같지 않지만, 여전히 강력한 구조이기 때문에, 알아볼 가치가 있다고 생각합니다.
