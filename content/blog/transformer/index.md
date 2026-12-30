---
title: "[논문 리뷰] Transformer : ChatGPT는 Transformer로 만들어졌죠."
date: 2026-01-31T23:12:31+09:00
categories: ["논문 리뷰"]
tags: []
summary: "현재 딥러닝의 흐름을 만들었다고 봐도 과언이 아닌 Transformer 모델의 구조를 처음 발표한 Google Brain 팀의 논문입니다. 당시에는 Machine Translation task를 해결하기 위해 제시한 구조였는데, 이렇게까지 큰 파장을 불러올 줄은 몰랐을 겁니다.…"
canonicalURL: "https://velog.io/@sybyrr/논문-리뷰-ChatGPT가-Transformer로-만들어졌죠"
---

> 해당 내용은 고려대학교 이상민 교수님의 COSE474 딥러닝 수업 및 고려대학교 강성구 교수님의 DATA304 빅데이터분석 수업에서 다룬 내용과 **'Attention Is All You Need (NeurIPS 2017)'** 논문을 기반으로 작성되었습니다.

현재 딥러닝의 흐름을 만들었다고 봐도 과언이 아닌 Transformer 모델의 구조를 처음 발표한 Google Brain 팀의 논문입니다. 당시에는 Machine Translation task를 해결하기 위해 제시한 구조였는데, 이렇게까지 큰 파장을 불러올 줄은 몰랐을 겁니다.

---

### 1. Motivation

Machine Translation task에서, 2017년 당시 가장 성능이 좋은 모델은 Encoder-Decoder 구조의 RNN 기반 모델이었습니다. 여기서도 attention을 통해서 문장의 여러 토큰들을 직접적으로 연결해줬죠. 즉, 이 논문에서  attention을 처음 제시한 것은 아니고, attention을 가장 기깔나게 써먹은 모델을 만들었다.. 정도로 이해하면 될 것 같네요. 

저자는 논문에서 CNN 및 RNN에 의존하는 기존 구조들을 모두 버리고, 제목에서도 알 수 있듯 **attention mechanism 하나만을 이용해 모델을 만드는** 과감한 선택을 합니다. 

그 이유는 기존 CNN 및 RNN의 문제점에 있었습니다. 

1. RNN 모델들은 순차적인 처리만 가능하므로, sequence 길이가 길어질수록 메모리 한계로 인해 성능이 제한된다. -> **병렬 처리가 필요하다!**
2. 병렬 처리가 목적인 CNN 기반 모델들은 먼 거리의 정보를 학습하기 힘들다. -> **먼 거리의 토큰들끼리 효과적으로 학습 가능해야 한다!**

Transformer는 이 두 문제점을 해결하는 구조를 제시합니다. 그 전에, 우선 self-attention이 무엇인지부터 살펴봅시다.

---

### 2. Self-Attention

> "Self-attention, sometimes called intra-attention is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence." (논문에서..) 

Attention이라는 개념은 '문장의 단어들을 vector로 표현(word embedding)할 때, 어떻게 문맥을 반영할 수 있을까?'에서 출발합니다. 컴퓨터가 자연어를 이해하기 위해서는 숫자로 변환하는 과정이 꼭 필요한데, 이때 단어의 진짜 의미를 반영하도록 vector를 구성하고 싶습니다.

![](01.png)

다시 말하면, 위 사진에서의 동의어(bank)를 문맥에 따라 다르게 표현하는 알고리즘을 만들어야 합니다.

보통 우리는 문장의 단어를 해석할 때, **앞에 나온 단어 또는 뒤에 나온 단어와 연결지어서 파악**하게 됩니다. 이게 attention의 high-level 아이디어입니다. 
특정 단어(center word)를 표현하기 위해서 본인만 보는 것이 아니라, **주변 단어(context word)들 각각에게 해당 단어(center word)에 대한 중요도를 부여하는 거죠.**

> "Some words in the surrounding context help us interpret the meaning of the target word." (SIide by 강성구 교수님)

왜 'self'가 앞에 붙냐면, _같은 sequence 내부에서_ 각 단어들이 다른 단어들에 attend하기 때문입니다.

이걸 구현하려면, target word의 embedding vector를 context word embedding의 가중합으로 표현하면 됩니다.

![](02.png)

여기서 $\alpha$는 context word들의 중요도로 이루어진 probability distribution이 됩니다. Attention score이라고도 부르는데, 이 score가 높으면 당연히 중요도가 더 높은 거겠죠.

그렇다면 $\alpha_{ij}$는 어떻게 계산할까요?
직관적으로 비슷한 vector representation을 가진 단어들이 서로에게 중요할 거고, 보통 vector 간의 유사도는 내적으로 표현하니까, 두 단어의 word embedding 간의 내적값을 계산 후 softmax 함수로 normalize해주면 됩니다.

<p align="center">
  <img src="03.png" width="400">
</p>

이때 분모는 center word와 모든 word(center word, context word 모두 포함) 간의 내적값의 exponential 합으로 이루어져 있습니다. 그래야 sum-to-one 확률분포가 되니까요. 

그런데, 여기 하나의 문제점이 있습니다. Context word는 Center word도 포함한다고 했죠. Center word embedding과 Context word embeddig vector에 차이가 없다면, 당연히 본인에게만 아주아주 높은 attention score을 부여하게 될 겁니다. 내적은 vector 간의 거리가 가까울수록 높으니까요. 

<p align="center">
  <img src="04.png" width="400">
</p>


그래서 나온 해결책이 바로 **Query, Key, Value**입니다. 하나의 단어를 3개의 서로 다른 embedding vector로 표현하면 문제를 해결할 수 있죠. 서로 다른 vector로 표현하기 위해서는, 서로 다른 weight matrix를 이용해 projection해주면 됩니다.

![](05.png)

우리의 목적은 중요도 $\alpha_{ij}$를 표현하는 겁니다. 즉, 'word i를 이해하기 위해 word j에 얼마나 집중해야 하는가?'를 알아내는 거죠.
이때 각 vector의 역할은 정해져 있습니다. 

- **Query** : 질문을 던진다. 'Which words are relevant to me?'
- **Key** :  각 contex word가 center word를 이해하는 데에 얼마나 중요한지 답변을 해준다. 'This is how important I am to you.'
- **Value** : Attention score을 이용해 실질적인 정보를 뽑아내는 장소이다.

이제 Center word와 Context word의 representation이 겹칠 일은 없습니다.
또 각각 다른 vector로 변했음에도, 같은 input $x_i$를 공유하므로 공통된 의미를 가지고 있습니다. 

이제 이 세 가지 vector를 어떻게 쓰는지 알아보기 위해 전체적인 그림을 다시 한 번 살펴보겠습니다.

![](06.png)

1. Input word $x_i$에 대해, matrix multiplication을 적용하여 Q, K, V의 세 가지 역할로 분담합니다. 
2. **Center word의 query vector와 Context word들의 key vector** 간의 내적값을 계산해 softmax function으로 normalize해줍니다. 이 확률값이 attention score가 됩니다.
3. 각 context word에서 계산된 **attention score을 가중치로 하여 context word의 value vector에 곱해줍니다.** 

처음에 언급했듯이 'target word의 embedding vector를 context word embedding의 가중합으로 표현'하는 것을 볼 수 있죠. 다만 Q, K, V를 이용해 더 똑똑하게 표현해주었을 뿐입니다.
이렇게 표현된 $a_i$가 바로 center word의 '문맥을 반영한' vector가 됩니다.

참고로 Transformer에서는 Q와 K의 내적값에 $\sqrt{d_k}$를 한 번 나누어주는데, 그건 Model Architecture 부분에서 다시 설명하겠습니다.

물론 self-attention을 한 번만 적용한다고 해서 바로 문맥을 반영하게 되지는 않겠죠? 실제 transformer에서는 이 self-attention layer을 여러 번 쌓아서 contextual relation을 propagate합니다.


<p align="center">
  <img src="07.png" width="400">
</p>

이때 contextual relation을 propagate한다는 뜻을 더 자세히 보겠습니다. 처음에 그다지 유사하지 않은 단어들이라도 다른 단어들을 통해 간접적으로 연결되어 있을 수 있죠. 

예를 들면 사진의 'picnic'와 'bank'는 문맥상 서로에게 중요한 역할을 하지만 처음부터 직접적으로 연결되어 있지는 않을 겁니다. 하지만 둘 다 'river'라는 같은 context를 보유하고 있다면, layer를 지날수록 서로가 서로에게 attend하며 점점 vector space에서 유사하게 바뀌겠죠. 

즉, 모델이 점진적으로 깊은 의미를 반영하며 '단순히 단어가 비슷하게 생겨서' 나오는 유사도 이상의 것을 감지할 수 있습니다.

#### Solving CNN, RNN's problem

이렇게 self attention 구조를 적용하면, 앞서 살펴본 두 가지 문제점을 해결할 수 있습니다.

1. 병렬 처리가 필요하다! -> **Matrix Multiplication으로 병렬화 가능**
2. 먼 거리의 토큰들끼리 효과적으로 학습 가능해야 한다! -> **Self Attention은 먼 거리의 token들도 직접적으로 attend 가능**

나아가, matrix multiplication은 GPU 친화적이므로, GPU를 중심으로 하드웨어 자원이 발달된 현재 상황에서 매우 적합한 구조라고 볼 수 있습니다.

---

### 3. Model Architecture

위에서는 self-attention에 대해서 소개해보았습니다. 이제 그 대단한 self-attention을 기반으로, transformer 모델이 어떻게 이루어져 있는지 알아보겠습니다. 먼저 high-level에서 큰 그림을 살펴보고, low-level으로 차례차례 설명하겠습니다.

#### Encoder and Decoder

Transformer는 encoder-decoder 구조를 사용했습니다. 이때 encoder는 input sequence를 특정한 representation으로 바꿔주는 역할을 합니다. 앞서 self-attention을 통해 단어들의 contextual representation을 만든 구조가 바로 encoder입니다. Decoder는, contextual representation을 참조해 output sequence를 만들어줍니다. 

<p align="center">
  <img src="08.png" width="500">
</p>

이때 decoder는 **한 번에 하나의 token을 생성**합니다. 문장 내의 모든 단어들에게 attend할 수 있던 encoder와 달리 decoder는 실질적인 단어 예측을 목적으로 하기 때문에, 본인 뒤에 생성되는 단어(query)들을 참조할 수 없습니다. 

한국어에서 영어로 번역하는 예시를 들자면, encoder는 한국어 문장의 정보를 다 보면서 embedding을 생성하고, decoder는 번역 중인 영어 문장을 보고 영어의 어순대로 문장을 만듭니다. 이때 decoder는 encoder가 정리한 한국어 문장도 attend할 수 있는데, 이건 나중에 알아보죠.

<p align="center">
  <img src="09.png" width="300">
</p>


그 유명한 transformer의 구조입니다. 왼쪽이 encoder, 오른쪽이 decoder입니다.

- Encoder : 6개의 동일한 block로 이루어져 있다. 각 block는 2개의 sub-layers로 이루어져 있는데, 첫 번째는 **Multi-head Attention**이고 두 번째는 Fully connected **feed-forword network**이다. 각 sub-layer마다 Layer normalization과 더불어 Residual connection을 함께 사용한다. 각 sub-layer의 output은 $LayerNorm(x + Sublayer(x))$이다. 

- Decoder : 6개의 동일한 block로 이루어져 있다. 각 block는 3개의 sub-layers로 이루어져 있는데, encoder 구조에 더해 Encoder와 Decoder의 representation을 모두 활용한 **encoder-decoder attention**이 추가되어 있다. Encoder와 마찬가지로 Layer Normalization 및 Residual Connection을 사용한다. 

#### Scaled Dot-Product Attention

앞서 설명한 self-attention에 더해 여기서는 하나의 trick을 추가했습니다. 바로 query와 key의 내적값에 $\sqrt{d_k}$를 나누어준 것입니다.

$$
Attention(Q, K, V) = [softmax(\frac{QK^T}{\sqrt{d_k}})]V
$$

![](10.png)

$d_k$는 key vector의 dimension입니다. 만약 이 dimension이 커지면, Q와 K의 절대적인 내적값도 함께 커집니다. 내적의 크기(절댓값)는 vector의 norm을 키울수록 커지니까요. 만약 이 내적값이 너무 커지게 되면, softmax function을 통과했을 때 확률 분포가 spiky해집니다. 큰 값은 너무 커지고, 작은 값은 너무 작아지는 거죠. 

문제는 이렇게 input의 절댓값이 커지면, softmax 함수 특성상 기울기가 0에 가까워집니다. 따라서 backpropagation시 가중치 업데이트가 잘 일어나지 않게 되는 거죠. 

왜 $d_k$도 아니고 $\sqrt{d_k}$로 나누는지는 논문의 주석 4에 나와 있습니다. 
만약 q와 k의 성분이 평균 0, 분산 1의 i.i.d. 확률변수라고 가정하면, 둘의 내적은 $q \cdot k = \sum_{i=1}^{d_k} q_ik_i$ 가 됩니다. 이때 독립인 확률변수들의 합의 분산은 분산의 합과 같기 때문에, $q \cdot k$는 평균이 0이고 분산이 $d_k$인 확률변수가 되겠죠. 즉 $\sqrt{d_k}$로 나누어줘야 다시 분산이 1로 바뀔 겁니다. 


#### Multi-head Attention (Encoder)

저자는 표현력을 기르기 위해 attention을 '양옆으로' 여러 번 적용했습니다. 하나의 head는 하나의 ($W^Q, W^K, W^V$) set을 의미합니다. 즉 multi-head attention은 **각 단어에 대해 Q, K, V 계산을 head 개수만큼 반복하는 구현 방식**입니다. 

각 head마다 다른 방식으로 initialize한 후, backpropagation으로 학습시키면 서로 다른 가중치를 지닌 여러 개의 ($W^Q, W^K, W^V$) set이 나오겠죠. 

![](11.png)

위의 그림처럼 multi head attention은 **병렬적으로** 동시에 이루어집니다. 

1. 단어마다 Q, K를 이용해 다른 단어들과 유사도 측정 후, 유사도에 V를 곱해 output을 만든다. 
2. 이 과정을 head 개수만큼 반복한다. 
3. 각 output을 concat한 후 W를 곱해 다시 입력 데이터의 크기로 만들어준다. (Residual connection 해야 하니까.)

이렇게 여러 개의 head를 사용하면, head마다 다른 특징을 학습해 풍부한 표현력을 기를 수 있다고 합니다. CNN에서 filter을 여러 개 사용하는 것과 같은 방식이라고 보면 됩니다.

#### Add & Normalization (Encoder)

Residual connection은 학습이 깊어짐에 따라 input 정보의 손실을 막기 위해 최종 output에 input을 더해주는 작업입니다. 

Layer Normalization은 MLP에서 배웠던 batch normalization과 달리, **하나의 instance(token)가 가진 feature dimension 전체의 평균과 분산을 구해 독립적으로 정규화**합니다. Batch normalization은 batch 내부의 여러 instance를 순회하며 계산했죠. 


![](12.png)

그림을 보면 이해가 더 쉽습니다. 이미지를 처리했던 CNN은 각 channel이 대부분의 input에서 같은 역할을 하고(ex. 세로선 찾기 등..), 고정된 크기의 input을 가지므로 batch norm이 효과가 있는데, NLP 모델의 경우 가변적인 크기의 input을 가지고 각 문장에서 독립적인 context를 가지기 때문에 layer norm이 효과가 있습니다. 


#### Feed Forward Networks (Encoder)

<p align="center">
  <img src="13.png" width="300">
</p>


Block 내부의 feed forward network는 **2개의 layer로 구성된 MLP**입니다. 

$$
FeedForward(x) = ReLU(xW_1 + b_1)W_2 + b_2
$$

이 FC layer을 통해 표현력을 더 올려줄 수 있습니다. 이때 같은 layer에서는 parameter을 공유하고, layer마다 고유한 parameter을 가지고 있습니다. 논문에서는 kernel size가 1인 convolution을 2번 적용하는 것으로 이해해도 좋다고 하네요.


#### Positional Encoding (Encoder)

Transformer는 단어를 순차적으로 처리하지 않고 병렬적으로 처리하기 때문에, 단어들의 순서에 관한 정보를 알 수 있도록 하는 positional encoding이 필수입니다.

모델에게 position을 알려주는 방법에는 여러 가지가 있고, 논문마다 적용하는 방식이 모두 다릅니다. 여기서는 고정된 사인 및 코사인 함수의 주기성을 이용했습니다.

![](14.png)

위 그림과 같이 Embedding layer 이후에 더해줌으로써 **상대적인 위치**를 알려줍니다.

#### Masked Multi-head attention (Decoder)

이제 decoder입니다. 한국어에서 영어로 번역하는 문제를 다시 생각해 봅시다. 앞서 말했듯이, decoder는 영어 문장을 순서대로 생성해야 하기 때문에 본인 뒤에 생성되는 영어 단어를 볼 수 없죠. Inference time에는 전혀 문제가 없습니다. 어차피 정답을 모르니까, decoder가 특정 시점에 생성한 output을 다음 시점의 input으로 집어넣어주면 되니까요. 

<p align="center">
  <img src="15.png" width="600">
</p>


한편, transformer를 train하는 도중에는 Teacher forcing이라는 기법을 쓰게 됩니다. Teacher forcing이란, **특정 시점에 decoder가 output으로 무엇을 생성하든 간에 다음 시점의 input으로 '정답'을 넣어주는 것**입니다. 

이렇게 하는 이유는 뭘까요? Inference time에 decoder가 동작하는 것처럼 train한다고 가정해 봅시다. 어느 시점에 transformer가 오답을 뱉는다면, 그걸 다음 시점의 input으로 넣을 때 또 오답을 뱉을 확률이 매우 높겠죠. 즉 한 번만 틀려도 그 시점부터는 우수수 무너지게 됩니다. 결국 loss가 엄청나게 높아져서, 학습이 너무나도 느려집니다. 더 중요한 건, 이러면 순차적으로 처리할 수밖에 없으니 병렬 처리가 불가능하다는 점이에요. 

그래서 teacher forcing을 쓰게 됩니다. 이렇게 **input에 정답 token을 고정해주면 병렬 처리도 가능하고, 학습도 더 원활하게 진행되겠죠.** 하지만 당연히 naive한 multi-head attention처럼 놔둘 수 없습니다. 본인 뒤에 생성되는 영어 단어를 보면 치팅이니까요! 

이게 바로 Mask가 필요한 이유입니다. 본인 뒤에 생성되는 영어 단어는 가려버리고, 본인과 본인 앞에 생성된 영어 단어만 볼 수 있도록 합니다.

![](16.png)
![](17.png)


고려대학교 김성범 교수님의 슬라이드를 가지고 왔습니다. 위 그림처럼 'am'를 input으로 받을 때는 'a', 'student'가 생성한 $q\cdot k$를 $-\infty$로 처리해주어 masking합니다. 이러면 softmax를 통과했을 때 값이 0이 되겠죠.

Masking 덕분에 우리는 순차적으로 계산할 필요 없이, 행렬 연산 한 번으로 모든 시점의 예측 결과를 동시에 계산하여 학습 속도를 획기적으로 높일 수 있습니다.

#### Encoder-Decoder Attention (Decoder)

이제 마지막입니다. Decoder가 사실 본인이 앞에서 생성한 영어 단어들만 볼 수 있는 건 아닙니다. 두 번째 self-attention sub-layer인 encoder-decoder attention에서는 encoder에서 생성한 한국어 문장의 embedding을 함께 참조합니다. **'지금 만드는 영어 단어가 한국어 원문의 어떤 단어와 짝이 맞는가?'를 살펴본다**고 볼 수 있습니다.

![](18.png)

위 그림처럼 query는 decoder의 input에서, key와 value는 encoder의 output에서 가져옴으로써 구현합니다.

---

### 4. Why Self-Attention?

저자는 논문에서 왜 이 Transformer가 RNN, CNN보다 나은지에 대해 설명합니다.

<p align="center">
  <img src="19.png" width="600">
</p>


1. sequence 길이가 representation dimension보다 작을 때 가장 빠르다. 그리고 대부분의 machine translation task에서는 이 전제가 성립한다.
2. self-attention은 모든 token을 직접적으로 연결하기 때문에, sequential operation이 O(1)의 복잡도로 나온다.
3. 2번과 같은 이유로, 가장 멀리 있는 정보들을 연결하는 최단 경로가 O(1)으로 짧다. 

이때 만약 complexity per layer을 개선하기 위해 최대 attention 길이를 r로 제한한다면(4번째 row의 'restricted'), 최단 경로가 O(n/r)로 증가하게 됩니다. 이 부분은 후속 연구로 남겨두었네요.

이후의 내용은 Machine Translation에서 SOTA를 달성했다는 말과 잡다한 training detail 등이므로 생략합니다.

---

### 5. Pros and Cons

이렇게 유명한 transformer 구조를 살펴보았습니다. Transformer는 긴 sequence에도 잘 작동하고, 병렬 처리가 가능해 GPU 친화적이라는 거대한 장점이 있습니다.

논문에 직접적으로 나오지는 않지만 단점도 존재합니다. 먼저 sequence 길이(n)에 따라서 computation cost가 O($n^2$)의 형태로 증가합니다. 또한 CNN 및 RNN에 비해 엄청난 양의 data를 요구합니다.

다음에 살펴볼 논문에서는 이러한 단점을 어떻게 해결하고, 다른 domain에서는 어떻게 적용할 수 있을지 알아보겠습니다.

마지막으로 Andrew Ng 교수님이 제시한 질문들에 답변을 하며 마치겠습니다.

>(1) 저자들이 달성하고자 한 목표는 무엇인가? -> CNN, RNN 구조를 제거하고 attention만으로 모델을 구성하여 병렬 처리를 가능하게 한다.
(2) 논문의 접근 방식에서 핵심적인 구성 요소는 무엇이었는가? -> Self-attention 
(3) 이걸 가지고 내가 무엇을 할 수 있는가? ->현존하는 transformer 기반 모델들의 근간을 알 수 있다.
(4) 참고문헌에서 어떤 내용을 팔로우하고 싶은가? -> Image domain에서 이를 어떻게 적용할지에 관해 알아보고 싶다.
