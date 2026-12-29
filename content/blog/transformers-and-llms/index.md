---
title: "[LLM] Transformers & Large Language Models"
date: 2026-01-18T00:49:19+09:00
categories: ["LLM"]
tags: []
summary: "LLM(Large Language Model)의 정의부터 알아봅시다. Language Model은 다음 등장할 토큰의 확률을 예측하는 모델입니다. Large가 붙은 이유는 10억 개도 훌쩍 넘기는 파라미터 개수를 가지고 있고, 수조 개의 토큰으로 학습되었으며, 계산할 때 많은…"
canonicalURL: "https://velog.io/@sybyrr/LLM-Transformers-LLM"
---

![](01.jpg)
스탠포드 강의를 들을 때면 항상 학생들의 질문에서도 많은 것을 얻어가는 것 같네요.

> 해당 포스트는 Stanford CME295를 기반으로 작성되었습니다.

### LLM Overview

LLM(Large Language Model)의 정의부터 알아봅시다. Language Model은 다음 등장할 토큰의 확률을 예측하는 모델입니다. Large가 붙은 이유는 10억 개도 훌쩍 넘기는 파라미터 개수를 가지고 있고, 수조 개의 토큰으로 학습되었으며, 계산할 때 많은 GPU를 필요로 하기 때문입니다. 

보통 LLM이라고 하면 Text-to-Text 모델, 즉 텍스트를 입력받아 텍스트를 생성하는 모델을 말합니다. 그 중 대부분이 Transformer의 decoder 구조를 떼어 만든 모델들이죠.

<p align="center">
  <img src="02.png" width="300">
</p>

앞서 말했듯이 LLM은 너무 크고 느립니다. 이런 본질적인 문제를 해결하기 위해 Decoder 구조를 어떻게 바꾸었는지, 또는 어떤 테크닉을 적용했는지 알아보겠습니다.

---

### MoE-based LLMs

LLM은 너무 많은 parameter를 가지고 있어서, 한 번의 computation 비용이 너무 비싸지는 문제가 있습니다. 따라서 '모든 가중치가 모든 연산에 유용한 것은 아니다'라는 아이디어로 이 문제를 해결하려고 했고, 그것이 바로 Mixture of Experts입니다. 

간단하게 예시를 들자면 수학 질문을 물어보았을 때 굳이 역사, 화학 관련 지식이 개입할 필요는 없겠죠.

<p align="center">
  <img src="03.png" width="400">
</p>

따라서 위의 사진처럼 모델을 여러 Experts로 나누고, Gating Unit(G)를 두어서 특정 입력에 대해 활성화할 Experts를 정합니다. 여기서는 'Sparse MoE'를 정의하기 때문에, top-k selection을 통해 일부의 Expert만 활성화시키게 됩니다. 

![](04.png)

MoE는 Feed Forward 과정에서 적용되어, 한 번 연산할 때 사용되는 파라미터의 개수를 효과적으로 절약합니다. 

하지만 문제점이 있었습니다. 기껏 experts를 나누어 두었더니, 대부분의 token에서 몇몇 experts만 활성화되고 나머지는 아예 작동을 하지 않는 것이었는데요, 그래서 loss function을 살짝 바꾸어 이 문제를 해결합니다.

![](05.png)

간단히 말하면, expert들이 선택될 확률의 분산을 loss term에 추가해 골고루 분배하도록 하는 것입니다. 

---

### Response generation

이제 LLM이 응답을 생성하는 과정(inference time)을 알아보겠습니다. LLM은 텍스트를 입력으로 받고, 텍스트를 출력하니까 기본적으로 Next Token Prediction을 수행합니다. 

<p align="center">
  <img src="06.png" width="600">
</p>

그렇다면 LLM이 여기서 어떻게 다음 토큰을 예측하는지 알아보겠습니다. 

#### Selecting Next Token

우선 Decoder을 통해서 다음 token에 대한 probability distribution이 나왔다고 합시다.

<p align="center">
  <img src="07.png" width="500">
</p>


가장 간단하게 생각할 수 있는 접근법은, 가장 확률이 높은 token을 선택하는 것입니다. 말하자면 greedy decoding이죠.

<p align="center">
  <img src="08.png" width="500">
</p>

그런데 이 방법을 선택하면, optimal solution을 찾는다는 보장이 없습니다. 그때그때 최적의 선택을 하기 때문에, 어느 순간의 선택이 그 이후 확률 분포에 영향을 미치게 되어서 전체 문장의 품질을 떨어뜨릴 수 있죠. (local optima에 빠진다!) 또, 응답의 다양성을 제한합니다. 요즘 ChatGPT나 Gemini 등을 사용해보면 똑같은 질문에도 항상 다른 응답을 하는데요, 이런 다양성이 보장되어야 사람처럼 풍부한 표현을 기대할 수 있습니다.

두 번째 접근법은 Beam Search입니다. 가장 probable한 k개의 '경로'를 유지하는 것이죠. 단순히 그때그때 k개의 token을 남기는 것이 아니고, 지금까지의 문장 전체 확률(joint probability)을 고려해서, k개의 문장만 남기는 것입니다. 

<p align="center">
  <img src="09.png" width="500">
</p>

그런데 이것도 문제가 있는 것이, 문장이 길어질수록 해당 문장의 joint probability가 작아지게 됩니다. 확률은 0과 1 사이의 값이고, 문장의 joint probability는 이 확률들을 곱해서 만들어지니까요. 따라서 짧은 문장만 선호하게 되죠. 또 여전히 다양성은 떨어집니다.

그래서 사람들은 주로 sampling 기법을 사용합니다. 생성된 probability distribution으로부터 직접 sampling하는 것입니다.

<p align="center">
  <img src="10.png" width="500">
</p>

하지만 너무 낮은 확률을 가진 token들이 sample되는 것을 원하지는 않겠죠. 그래서 top-k개 token 중에서만 sample하거나, cumulative probability가 특정 임계값을 넘는 token들 중에서만 sample하는 기법이 있습니다. 

#### Probability Tweak

위에서는 probability distribution이 주어졌을 때, 어떻게 token을 선택할 것이냐를 알아봤습니다. 이제는 이 probability들이 어떻게 생성되는가를 알아볼 차례입니다.

기본적으로는, Transformer layers와 Linear layer을 거쳐, softmax를 통과해 분포가 만들어집니다. 하지만 LLM을 다룰 때는, 이 확률분포를 나이브하게 쓰지 않고 temperature이라는 개념을 이용해서 하나의 후처리를 해줍니다. 

![](11.png)

Linear layer로부터 logit을 구하고 softmax를 통과시키기 전에, logit을 Temperature(T)로 나누어줍니다. T는 확률 분포의 모양을 결정하게 되는데, T가 1보다 작을수록 분포가 spiky해지고, 1보다 클수록 분포가 flat해집니다. 


<p align="center">
  <img src="12.png" width="600">
</p>

식을 자세히 보면 T가 작을수록 원래 logit이 컸던 token은 확률값이 더 커지고, 원래 logit이 작았다면 확률값이 더 작아집니다. 즉, 원래 logit이 낮았던 token들이 선택될 기회가 크게 제한되는 겁니다. 반대로 T가 크다면, logit이 낮았던 token들도 선택될 기회가 더 많아지겠죠. 

다시 말하면, T가 작을수록 답변이 더 논리적이지만 단조로워질 겁니다. 반대로 
T가 클수록 답변이 다양하고 창의적으로 변하겠죠. 만약 수학 문제를 푼다면 T를 작게, 창의적 글쓰기를 한다면 T를 크게 하는 것이 유리하겠네요. 


모델이 응답을 생성하는 과정을 다시 한 번 정리하자면 모델이 Attention 및 linear layer을 거쳐 logit을 생성한 후에, temperature을 이용해 logit에 변화를 주고(후처리 1), softmax 함수를 이용해 확률 분포로 만든 뒤, top-k sampling 등의 기법(후처리 2)으로 최종 token을 선택하게 됩니다.

---

### Prompting Strategies

이제 응답이 어떻게 생성되었는지 알았으니까, 이 모델의 구조를 유지한 후 어떻게 하면 더 좋은 응답을 생성할 수 있을지 알아보겠습니다. 참고로 특정 지점을 넘어서서 너무 긴 context를 준다면 오히려 답을 찾는 데에 어려움을 겪을 수 있다고 하네요. LLM을 사용할 때 참고할 사항입니다. 

#### In-context Learning

먼저 프롬프트의 기본적인 종류를 알아보겠습니다. 예시를 주지 않는 zero-shot learning과 몇 가지의 예시를 주는 few-shot learning이 있습니다.  


<p align="center">
  <img src="13.png" width="600">
</p>

예시를 주는 쪽이 일반적으로 더 성능은 좋겠지만, task가 복잡할수록 예시를 주기는 힘들겠죠. 또 sequence의 길이가 필연적으로 늘어나므로, cost도 더 증가할 겁니다. 

어쨌든, 모델에게 어떻게 task를 수행해야 하는지 명시적으로 알려준다면 같은 모델을 쓰더라도 좀 더 좋은 결과를 낼 수 있다는 것이 핵심이고, 여전히 이에 관한 연구가 진행되고 있다고 합니다.

#### Chain of Thought

이제 본격적으로 답변 품질을 높이는 기법을 알아보겠습니다. Chain of Thought는 단순히 답만 내놓는 대신, 풀이 과정(Reasoning)을 함께 설명하도록 유도하는 방식입니다. Interpretabiliity가 올라간다는 장점이 있습니다.

<p align="center">
  <img src="14.png" width="600">
</p>


#### Self-Consistency

Self-Consistency는 CoT를 강화시키기 위한 기법입니다. 같은 query에 대해 여러 개의 inference 경로를 병렬적으로 생성하고, 여러 개의 답변들을 aggregate하여 최종 답변을 생성합니다. 

<p align="center">
  <img src="15.png" width="600">
</p>

물론 성능은 좋아지겠지만, 계산량이 몇 배로 늘어가기 때문에 trade-off가 생깁니다.


### Inference Optimizations

이제 LLM이 답변을 생성할 때(Inference time) 더 효율적으로 만들어주는 몇 개의 기술들을 알아보겠습니다.

#### KV caching 

Masked Multi-Head Attention에서, 우리는 다음 token을 예측하기 위해 이전 token들의 key와 value representation이 필요합니다. 이걸 매번 계산하는 것보다는, 이전에 계산해둔 값들을 메모리에 저장해두는 것이 더 편하겠죠. 

![](16.png)

KV cache에 모든 k, v를 저장하면 너무 많은 용량이 필요합니다. 그래서 보통은 Multi-head에서 query들을 여러 개의 그룹으로 나누고, 그룹 내에서는 한 쌍의 K, V head를 사용하도록 합니다. 이것이 GQA(Grouped Query Attention)라고 불리는 기법입니다.

#### PagedAttention

KV chache를 쓰면, 문장 길이가 얼마나 될지 모르기 때문에 메모리 공간을 크게 잡아놓습니다. 이러면 실제로 쓰지 않는 공간이 많아져 메모리가 낭비될 수 있습니다. 

그래서 PagedAttention은 데이터를 block단위로 쪼개서 관리합니다. 문장이 생성되다가 현재 블록이 꽉 차면, 메모리 어딘가에 있는 빈 블록을 가져와 저장합니다. 그리고 block table에 논리적인 위치를 기록해둡니다. 

이렇게 하면 필요할 때만 블록을 할당하므로, 미리 메모리를 예약해둘 필요도 없고, 공간 낭비도 크게 줄어듭니다.

<p align="center">
  <img src="17.png" width="550">
</p>

이건 Efficient Memory Management for Large Language Model Serving with PagedAttention이라는 논문에서 제시된 기법인데, 무려 한국인이 1저자인 논문입니다..!


#### Latent Attention

Multi-head attention에서, token을 K와 V로 project하기 위한 matrix가 각각 head의 개수만큼 필요합니다. 그러면 너무 많은 메모리를 사용하게 되니까, LoRA처럼 이 projection matrix를 factorize한다는 생각을 합니다. 

즉, 입력 token이 들어오면, K, V를 각각 만들어 저장하는 것이 아니라, latent vector 하나로 압축해서 저장합니다. 이 latent vector은 모든 head가 공유합니다.

<p align="center">
  <img src="18.png" width="600">
</p>

따라서 하나의 token별로 하나의 representation만 저장되는 거죠.

실제 연산시에는 이를 효율적으로 복원하는 작업이 수행됩니다. DeepSeek-V2 논문에서 제시한 대단한 수학적 디테일들이 있는데, 이건 기회가 된다면 논문 리뷰에서 다루겠습니다. 


#### Speculative Decoding

LLM의 느린 추론 속도를 획기적으로 높이기 위해서, LLM의 본질적인 구조를 보완하고자 했습니다. 원래 LLM은 autoregressive 방식을 쓰는데, 이 말은 앞 단어가 나와야만 뒷 단어를 만들 수 있다는 뜻입니다. 아무리 좋은 GPU를 쓰더라도 한 번에 하나씩만 만들어야 하고, 병렬 처리가 불가능하죠.

따라서 두 개의 모델을 사용합니다. 먼저 크기가 작은 Draft LLM으로 forward pass를 진행해 token을 생성한 다음, 크기가 큰 Target LLM으로 검증하게 됩니다. 

<p align="center">
  <img src="19.png" width="500">
</p>

<p align="center">
  <img src="20.png" width="500">
</p>

Target LLM에는 input token뿐 아니라 Draft LLM이 생성한 token도 함께 입력해줍니다. 

그 이후에는, rejection algorithm을 따라 token을 생성합니다. Draft LLM이 생성한 token들에 대해, Target LLM이 예측한 확률(Q)이 Draft LLM(P)이 예측한 확률(P)보다 크다면 무조건 accept하고, Q가 P보다 작다면 1-q/p의 확률로 reject하게 됩니다. Q와 P의 차이가 클수록 reject될 가능성이 높아지겠죠.

Reject된 지점의 token을 Target LLM이 재생성하고, 그 지점부터 Draft LLM이 다시 token을 생성해 Target LLM에게 넘겨주는 과정을 반복합니다. 


#### Multi-Token Prediction

Multi-Token Prediction은 Speculative Decoding의 아이디어를 하나의 모델로 통합해버린 기법인데, 간단하게 말하자면 모델 스스로가 한 번에 여러 개의 단어를 예측하도록 하는 것입니다. 

<p align="center">
  <img src="21.png" width="500">
</p>

그래서 training time에는 Next Token Prediction이 아닌 'Multi Word Prediction'을 하게 됩니다. 

Test time에는, 여러 개의 head들이 draft model의 역할을 하고 첫 번째 head가 target model의 역할을 하게 됩니다. 따라서 메인 head가 현재 단어를 만들 때, 보조 head들이 내놓은 미래의 단어들을 같이 볼 수 있게 되는 것이죠. 이러면 모델을 2개 사용할 필요 없이, 모델 하나로 speculative decoding이 가능합니다.

아래는 Inference Optimization의 summary입니다.

<p align="center">
  <img src="22.png" width="600">
</p>

---
