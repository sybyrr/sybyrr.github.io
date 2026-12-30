---
title: "[논문 리뷰] LoRA : Low-Rank Adaptation of Large Language Models"
date: 2026-04-28T15:59:15+09:00
categories: ["논문 리뷰"]
tags: []
summary: "논문이 나왔을 시점에는 이미 GPT-3와 같은 large language model들이 few-shot prompting만으로도 좋은 성능을 보이고 있었습니다. 다만 이런 모델들은 train set에서 본 적이 없는 task에는 기대에 미치지 못하는 성능을 보입니다. 사람들이…"
canonicalURL: "https://velog.io/@sybyrr/논문-리뷰-LoRA-Low-Rank-Adaptation-of-LargeLanguage-Models"
---

>해당 내용은 'LoRA : Low-Rank Adaptation of Large
Language Models (ICLR 2022)' 논문을 기반으로 작성되었습니다.

## 1. Motivation

논문이 나왔을 시점에는 이미 GPT-3와 같은 large language model들이 few-shot prompting만으로도 좋은 성능을 보이고 있었습니다. 다만 이런 모델들은 train set에서 본 적이 없는 task에는 기대에 미치지 못하는 성능을 보입니다. 

사람들이 LLM을 사용하는 주 목적 중 하나가 바로 코드 작성인데요, 자연어를 코드로 변환하는 task는 인터넷 상에 없는 유형이므로, 특정 task에 맞추어서 모델을 훈련시키는 fine-tuning이 필수적입니다.

**문제는 모델 size가 점점 커진다는 점입니다.** GPT-1에서 약 1.2억 개였던 parameter 수가 GPT-3에서 1,750억 개로 1,000배 이상 증가했고, 이를 full fine-tuning하려면 weight 외에도 gradient와 optimizer state까지 VRAM에 올려야 해서 약 1.2TB의 메모리가 필요합니다. 하드웨어가 무한정 제공되지 않는 이상 이는 반드시 해결해야 할 문제입니다.

![](01.png)

---

## 2. Aren't Existing Solutions Good Enough?

물론 이런 문제를 가만히 두었을 리는 없습니다. LoRA 이전에도 parameter 개수를 줄여서 효율적으로 학습하려는 여러 시도가 있었습니다. 그 중에서 논문에 소개된 두 가지 방법을 간단하게 소개하겠습니다.

### Adapter Layer

첫 번째는 adapter layer을 원래 모델 구조에 추가하는 방법입니다.


<p align="center">
  <img src="02.png" width="600">
</p>


말 그대로 원래 transformer block에 adapter layer를 추가해 그 부분만 학습시키고, 나머지는 고정시키려는 시도입니다.

이 방식은 adapter layer을 순차적으로 처리해야 하기 때문에, 병렬 처리에 특화된 GPU 구조상에서 큰 병목이 됩니다. 즉, 파라미터의 개수가 적어도 adapter는 sequential하게 처리되므로 batch size가 작을 때 inference latency가 상대적으로 커집니다.

자세히는 batch size와 관계없이 adapter layer을 통과하는 시간은 고정되어 있으므로, online inference와 같은 상황에서는 전체 inference time 중에서 adapter layer을 통과하는 비중이 full fine-tuning 모델에 비해 상대적으로 커집니다.

또 무엇보다 성능이 full fine tuning보다 떨어져서, 성능과 효율성의 trade-off를 야기합니다.

### Prefix Tuning

두 번째는 모델을 고정시키고, input data의 맨 앞에 learnable token을 추가하는 방식입니다. 

이 구조의 한계는 명확합니다. 모델이 사용 가능한 sequence 길이가 줄어들어 제약이 생기게 되고, prefix token이 더 추가된다고 해서 성능이 단조증가하지 않습니다. optimal한 prefix token 개수를 찾기 위해서 비용이 추가적으로 발생하는 거죠.

---

정리하자면, full fine-tuning은 train하기도 어렵지만 파생된 모델 자체도 너무 커서 비효율적입니다. 첫 번째 대안으로 제시된 adapter layer는 inference latency 문제가 있고, 두 번째 대안으로 제시된 prefix tuning은 모델이 사용할 수 있는 token 개수를 제한하여 만족스럽지 않습니다.


## 3. Methodology

LoRA는 매우 단순한 아이디어를 제시합니다. **기존 모델의 pretrained weight matrix 옆에 low rank의 $B,A$ matrix를 붙여, $A$와 $B$만 업데이트합니다. Inference time에는 $BA$를 기존 weight와 합쳐서 하나의 module로 사용하죠.**

<p align="center">
  <img src="03.png" width="450">
</p>

$BA$ matrix 자체는 $W_0$와 동일한 크기를 가지지만, rank가 1~4로 훨씬 작습니다. 즉, train time에 update해야 할 parameter 개수가 비약적으로 줄어듭니다.

이렇게 하면 다음과 같은 장점이 있습니다.

- model 하나를 fine-tune할 때 VRAM 사용량을 약 1/3로 줄인다(1.2TB -> 350GB)
- Inference latency가 없다.
- Trainable parameter 개수가 적어 학습이 빠르다.
- Full fine-tuning에 대적할 만한 성능을 보인다.

저자는 $W_0$를 recover한 후 $BA$를 $B'A'$로 교체해 더하는 것만으로도 쉽게 서로 다른 fine-tuned model을 사용할 수 있다는 점을 강조합니다. 이렇게 하면 어떤 task에 fine-tune시켰든 간에 원래 모델과 inference time의 차이가 없습니다.

### Generalization of Full Fine-tuning

그렇다면 low-rank matrix를 학습시키는 것으로 어떻게 full fine-tuning과 비슷하거나 오히려 더 나은 성능을 보일 수 있는지 알아보겠습니다.

저자들은 다음 2가지 질문을 던짐으로써 LoRA가 full fine-tuning의 일반화라고 주장합니다.

>1) Do we need to fine-tune all the parameters? ( = 어느 weight matrix에 adapter을 붙일 것인가?)
> 2) How expressive should the matrix updates be in terms of matrix rank? ( = rank r을 어떻게 설정할 것인가?)

fine-tuning을 다음과 같이 좌표평면으로 표현하겠습니다. 1번 질문은 y축으로, 2번 질문을 x축으로 표현했습니다.

![](04.png)


Full rank(d*d) matrix는 d-dimensional vector에서 어떤 linear transformation이든 표현할 수 있습니다. 반면에 두 개의 decomposed matrix를 사용한다면, 표현할 수 있는 linear transformation의 개수는 제한됩니다. 

![](05.png)

이론상 $B,A$의 rank r을 잘 조절한다면, 어떤 형태의 $\Delta W$도 만들어낼 수 있습니다. 오른쪽 위로 갈수록 $\Delta W$의 표현력이 높고, 왼쪽 아래로 갈수록 $\Delta W$의 표현력이 낮습니다. 따라서 가장 오른쪽 위의 점은 full fine-tuning이 됩니다. r을 d로 키우기만 하면 full fine-tuning을 restore할 수 있는 거죠.

놀라운 점은 원점에 가까운 점도 full fine-tuning만큼 성능이 나온다는 것입니다. 그 이유는, **LLM이 새로운 task를 배울 때 실제로 필요한 dimension은 일반적으로 매우 적기 때문입니다(Aghajanyan et al., 2020)!** 


실제로 위에서 말한 full rank matrix와 low rank matrix를 각각 학습시켰을 때, 두 모듈이 학습한 핵심적인 방향이 거의 같았습니다. 다시 말해, 가장 중요한 정보를 가지고 있는 vector들의 방향이 서로 많이 겹쳤습니다.

![](06.png)

위 그림은 같은 pretrained model에서 rank r=8로 학습한 A matrix와 rank r=64로 학습한 A matrix의 singular vector들이 얼마나 겹치는지를 본 그림입니다. 오른쪽 2개 그림을 보시면, 두 matrix는 상위 1~2개의 vector만 상관관계가 크고 나머지는 거의 관련이 없습니다.

![](07.png)

이번에는 rank를 똑같이 64로 두고, 시드만 다르게 한 두 matrix를 비교했습니다. 보시다시피, 두 matrix는 왼쪽 위의 일부분만 매우 비슷하고, 나머지는 거의 무관합니다. 따라서, 이들이 공유하는 진짜 task-relevant한 방향은 매우 소수이고, 나머지는 noise에 가깝습니다. 

이에 더해 저자들은 $\Delta W$는 $W$ 안에 이미 존재하지만 강조되지 않았던 task-specific한 방향을 골라내서 증폭시킨다는 신기한 발견을 하게 됩니다.

![](08.png)

$\Delta W$는 random matrix보다 $W$와 더 큰 연관이 있고, amplification factor가 매우 큽니다. 즉, $\Delta W$는 $W$ 안에 있는 어떤 vector를 골라서 강하게 증폭시킵니다. 다만, $W$의 top-n 방향으로 project하면 상관관계가 매우 줄어듭니다. 따라서 이미 강조되었던 방향들을 더 크게 증폭시키는 것이 아니라 크기가 작은 방향들을 증폭시킵니다.

정리하자면, pretrained $W$는 대부분의 domain에서 유용한 feature direction을 이미 학습해두었습니다. 다만 **pretrained domain에서는 사용 빈도가 낮아서 약하게만 존재하는 소수의 direction들을 LoRA가 증폭시켜 사용**합니다. 그래서 **작은 rank로도 좋은 fine-tuning**을 할 수 있는 것입니다.

### Training Time

LoRA를 이용해 train할 때는 다음과 같이 $A, B$ matrix를 attention layer에 붙입니다. 

<p align="center">
  <img src="09.png" width="500">
</p>


우선 A를 random noise로, B를 zero로 초기화합니다. Forward pass에서는 $W_0$와 $A,B$를 각각 지난 후 합쳐서 output을 구합니다. 그리고 backward pass에서는 pretrained model을 그대로 두고, $A, B$ matrix만 업데이트합니다.

<p align="center">
  <img src="10.png" width="500">
</p>


이때 $\Delta W_0$는 $\alpha \over r$로 scale됩니다. 

$$
h = W_0x + {\alpha \over r} BAx
$$

${\alpha \over r}$로 나누는 이유는, r이 커졌을 경우에 $BA$의 크기도 함께 커지는 것을 막기 위해서입니다. 만약 출력값이 너무 커지면, loss도 커지고 gradient 크기도 커집니다. update 크기를 맞추기 위해서는 $r$이 바뀔 때마다 learning rate를 다시 튜닝해야 하죠.

즉 $r$을 바꾸더라도 출력값의 scale을 $r$에 무관하게 유지하기 위해서 보정하는 것입니다. 여기서 $\alpha$는 adapter가 얼마나 전체 output에 영향을 줄지를 나타내는 hyperparameter인데, 보통 처음 시도한 $r$로 고정해둡니다. 


### Inference Time

Inference time에는 학습이 끝난 $BA$ 행렬을 기존 $W_0$ 행렬에 더해서 하나의 weight matrix로 만듭니다. 

앞서 말했듯이, 이렇게 하면 inference time에 기존 모델과 비교해서 additional latency가 전혀 생기지 않습니다.


## 4. Experiments

### Performance

<p align="center">
  <img src="11.png" width="600">
</p>

LoRA를 이용해 fine-tuning하면 훨씬 적은 수의 parameter로도 full fine-tuning model의 성능과 비슷하거나 더 나은 모습을 보입니다. 

LoRA는 분명 full fine-tuning을 적은 파라미터로 근사한 방법인데, 성능이 더 나을 수 있는 이유가 무엇일까요?

우선 low-rank matrix만 학습시킴으로써, 어느 정도의 regularization 효과가 발생했습니다. 탐색이 가능한 hypothesis space 자체를 줄여서 noise가 들어갈 여지가 줄어드는 거죠. 또 pretrain으로 얻은 좋은 weight들을 상당 부분 유지하기 때문에 generalization 성능이 더 좋아졌을 겁니다.

### Scaling up

<p align="center">
  <img src="12.png" width="600">
</p>

LoRA는 trainable parameter 개수가 늘어나더라도 비슷한 성능을 보입니다. 반면, 다른 방법들은 앞서 말한 것처럼 성능이 어느 순간 떨어지죠. 

---

## 5. Conclusion

LoRA는 pretrained weight를 freeze하고 low-rank matrix만 학습하는 간단한 아이디어를 통해 full fine-tuning의 비용 문제와 기존 PEFT 방법들의 한계를 동시에 해결했고, 아직도 널리 쓰이며 QLoRA 등 여러 variation들이 등장했습니다.

또한 downstream adaptation이 pretrained model 안에 이미 존재하는 task-specific한 direction들을 증폭하는 과정이라는 insight도 제공했습니다.
