---
title: "[RL] PPO (3)"
date: 2026-06-06T16:37:27+09:00
categories: ["강화학습"]
tags: []
summary: "이번 단원에서는 본격적으로 PPO를 공부합니다. 이전 단원에서 TRPO에 대해 배웠는데요, TRPO는 policy update를 constrained optimization problem으로 정의하고, 그걸 풀기 위해서 Fisher information matrix를 사용했죠.…"
canonicalURL: "https://velog.io/@sybyrr/RL-PPO-3"
---

> PPO (3) : PPO

이번 단원에서는 본격적으로 PPO를 공부합니다.


## 1. Limitations of TRPO

이전 단원에서 TRPO에 대해 배웠는데요, TRPO는 policy update를 constrained optimization problem으로 정의하고, 그걸 풀기 위해서 Fisher information matrix를 사용했죠. 

하지만 TRPO는 3가지의 큰 병목이 존재합니다.

#### Bottleneck 1 : The Curse of 2nd order optimization

TRPO는 adaptive step size를 정하기 위해 2nd order derivation을 사용합니다. 하지만 여기서 계산되는 Fisher information matrix의 크기는 policy network의 parameter 개수 N에 따라서 N*N으로 증가합니다.

요즘처럼 high-dimensional deep network를 사용한다면 matrix를 저장하는 것만으로도 엄청난 메모리 비용이 듭니다. 물론 Conjugate gradient라는 우회 수단이 있습니다만, 반복 루프 때문에 여전히 계산 속도가 느리다는 병목이 남습니다.

#### Bottleneck 2 : No Minibatch SGD 

TRPO는 현재 policy에서 data를 수집한 뒤, 그 data를 보고 제약 조건($\delta$) 안에서 갈 수 있는 가장 먼 지점을 계산해 그 지점으로 이동합니다. 거리는 KL divergence로 계산한다고 했죠. 

문제는 KL을 계산할 때에는 항상 전체 data를 기준으로 계산해야 한다는 겁니다. TRPO의 한 step은 '$\pi_{old}$ 기준 $KL<=\delta$를 만족시키는 가장 큰 step'을 수학적으로 계산한 답입니다. 이 계산은 전체 batch에 대한 gradient와 Fisher matrix로 풀립니다. 즉 KL은 전체 batch를 한 덩어리로 봤을 때의 평균 거리입니다. 

batch data를 모두 이용해서 갈 수 있는 최대 step이 $\delta$ 안에 있는 data를 썼다고 해도, 한 번 update마다 출발 지점 자체가 움직여버리니까 점점 $\pi_{old}$로부터 멀어질 수밖에 없습니다.

또 batch data를 여러 mini-batch로 쪼개면, 한 step을 갔을 때 전체 batch로 계산한 step만큼 간다는 보장이 없죠. 미리 계산되지 않은 data 집합으로 움직이니까, 한 번 움직인 후에서야 KL이 $\delta$를 넘었는지, 넘지 않았는지 알 수 있습니다. 그런 상태로 여러 step을 움직이다 보면 언젠가 $\delta$를 넘을 가능성이 높아지는데, 그러면 TRPO의 가정이 깨져버리죠. 

만약 사후적으로라도 제약을 넘은 걸 안다면 update를 멈추면 되지 않냐고 할 수도 있는데, 그게 바로 PPO의 아이디어가 됩니다.

어쨌든, TRPO는 full batch update를 강제합니다. 데이터를 충분히 모은 다음에야 한 step을 갈 수 있으니까, 이론적으로는 과거 data로 업데이트할 수 있음에도 full batch에 묶여 sample efficiency가 그리 좋지 않습니다. 

#### Bottleneck 3 : Optimizer Incompatibility

Supervised learning에서는 Adam, RMSProp과 같이 이전 gradient의 moving average를 모은 뒤에 업데이트함으로써 안정성을 확보합니다. Supervised learning에서는 step size에 대한 제약이 딱히 없고 loss가 내려가기만 하면 어떤 step size를 쓰든 큰 문제가 발생하지 않기 때문에 이런 후처리가 자유롭습니다.

하지만 TRPO는 앞서 말했듯이 수학적으로 엄격하게 정의된 문제를 풀어서 나온 답을 gradient로 쓰기 때문에, 후처리를 가할 여지가 없습니다. 다른 trick을 섞는 순간 KL 제약을 지킨다는 보장에서 벗어나죠.

흐름 자체도 너무 복잡해져서, transformer와 같은 다른 architecture로 adapt하기도 어렵습니다.

## 2. PPO

PPO도 TRPO와 같이 surrogate objective $\mathcal{L}_\pi(\pi')$를 최대화하되, 근사를 유지하기 위해서 old policy와 new policy의 간격을 크지 않게 만들고자 하는 알고리즘입니다.

하지만 TRPO와 달리 2nd order gradient와 hard constraint 없이 근사적인 제약으로 이 문제를 풀어냅니다. 크게 두 가지 방법이 있습니다.

#### 1) Adaptive KL Penalty

첫 번째는 똑같이 constraint optimization 문제로 정의합니다. 다만 hard constraint가 아닌 '너무 멀어지면 벌점을 주는' 방식으로 제약을 완화합니다.

$$
\begin{aligned}
\theta_{k+1} &= \arg\max_{\theta} \mathcal{L}_{\theta_k}(\theta) - \beta_k \bar{D}_{KL}(\theta \| \theta_k) \\
\bar{D}_{KL}(\theta \| \theta_k) &= \mathbb{E}_{s \sim d^{\pi_k}} D_{KL}\big(\theta_k(\cdot|s),\, \pi_\theta(\cdot|s)\big)
\end{aligned}
$$

이제 hard constraint가 사라졌으니, mini-batch update가 가능하다는 큰 장점이 있습니다.

adaptive KL penalty라는 이름에 걸맞게 penalty coefficient $\beta_k$는 상황에 맞추어 매 iteration마다 자동으로 변합니다. 한 step을 갔을 때 측정한 KL이 너무 크면 $\beta_k$가 커져서 제약이 강화되고, 반대로 너무 작다면 $\beta_k$가 작아져서 제약이 약화됩니다. 

![](01.png)

알고리즘은 위와 같습니다. $1.5\delta$와 $\delta/1.5$를 기준으로 사후 조절을 하다 보니 몇몇 iteration에서는 KL 제약을 벗어나는 step size를 가지게 되지만, 대부분은 그렇지 않다고 합니다.

#### 2) Clipped Objective

두 번째 방법이 더 general하게 많이 쓰이는 버전입니다. Step size의 제약을 만족시키기 위해 KL을 직접 재는 것이 아니라, policy가 멀리 가려는 동기 자체를 objective function에서 제거합니다. 

먼저 새 policy가 action $a_t$를 old policy에 비해 얼마나 많이 택하는지를 나타내는 ratio $r_t(\theta)$를 정의합니다. 만약 두 policy가 똑같다면 ratio는 1일 거고, new policy가 멀어질수록 ratio도 1에서 벗어납니다.

$$
r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_k}(a_t|s_t)}
$$

그 다음, objective function을 다음과 같이 정의합니다.

$$
\mathcal{L}^{CLIP}_{\theta_k}(\theta) = \mathbb{E}_{\tau \sim \pi_k} \left[ \sum_{t=0}^{T} \min\Big( r_t(\theta)\hat{A}^{\pi_k}_t,\ \mathrm{clip}\big(r_t(\theta), 1-\epsilon, 1+\epsilon\big)\hat{A}^{\pi_k}_t \Big) \right]
$$

이 함수를 최대화하기 위해 update합니다. 보통 $\epsilon$은 0.2로 잡습니다. 

- 첫 번째 항은 원래의 surrogate objective입니다. advantage가 좋은 action의 probability를 키우도록 합니다. 
- 두 번째 항도 같은 식이지만, $r_t(\theta)$가 [0.8,1.2]에서 벗어나면 그 경계값으로 clip합니다. 

이 둘 중 작은 값을 골라 surrogate objective로 사용합니다.

핵심은 clip이 항상 작동하는 것이 아니라, advantage의 부호와 ratio가 움직인 방향의 조합에 따라서 작동 여부가 갈립니다. 

먼저 advantage가 양수일 때, 즉 new policy가 고른 action이 좋은 action일 때를 생각해봅시다. 이때 new policy는 $r_t(\theta)$를 최대한 키우려 합니다.

하지만 $r_t(\theta)$가 1.2를 넘어간다면 아무리 커져봤자 두 번째 항에서 1.2로 clip됩니다. objective function은 최종적으로 min 값을 선택하므로 unclipped된 값을 무시하고 clip된 값을 선택하죠. 다시 말해 아무리 reward가 큰 action을 선택하더라도 policy를 너무 많이 움직이지 말라고 제약하는 겁니다. 

advantage가 음수라면 어떨까요? 이 경우에는 policy가 $r_t(\theta)$를 최소화하려고 노력하는 것이 이상적입니다. 그런데 만약 policy가 잘못 판단해서, $r_t(\theta)$를 $1+\epsilon$보다 더 크게 만들도록 update했다고 칩시다.

advantage는 음수이므로, unclipped된 첫 번째 항이 1.2로 clipped된 두 번째 항보다 작아집니다. 따라서 이번에는 objective function이 unclipped된 값을 선택합니다. 잘못된 방향으로 대차게 update했으니 엄청난 양의 penalty가 주어지겠죠.

정리하자면, 만약 policy가 좋은 방향으로 움직인다면(advantage가 양수) 너무 많이 update하지 않도록 제약해서 근사의 validity를 유지시키고, 나쁜 방향으로 움직일 때(advantage가 음수)는 그에 대한 full penalty를 한도 없이 노출시켜 좋은 방향으로 update하도록 강제합니다.

> PPO is a conservative manager: it places a ceiling on your rewards when you win ($\hat{A}>0$), but leaves the floor wide open to penalize you when you fail ($\hat{A}<0$).

이제 objective function을 $r_t(\theta)$에 대해 그린 그래프를 살펴봅시다.

![](02.png)

왼쪽이 advantage가 양수일 때, 오른쪽이 음수일 때입니다. 앞서 말했듯이, 좋은 방향으로 움직일 때에 한해서는 policy가 너무 많이 움직이는 것을 방지해서 policy가 너무 멀어질 동기 자체를 제거합니다.

## 3. Case Study on PPO (ICLR '20)

> Engstrom et al., Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO (ICLR 2020)

위 논문에서는 PPO가 좋은 성능을 보이는 이유가 정말 clipped objective에 있는지를 의심합니다. 논문에서는 clipped objective가 PPO의 성능 향상에서 상당히 minor한 역할을 한다고 주장합니다. 실제 PPO의 강점은 논문에서 잘 드러나지 않은 code-level 안정화에 있다는 거죠.

실제로 clipping mechanism을 제거하고, code trick을 유지시켰더니 기존 PPO와 비슷한 성능을 보였습니다.

반대로 clipping만 유지하고 나머지를 제거했더니 상당한 성능 저하를 보였습니다.

![](03.png)

물론 이건 특정 논문의 주장일 뿐, 학계에서 완전히 정설로 받아들여진 것은 아닙니다. PPO는 여전히 대부분의 연구에서 강력한 baseline으로 사용됩니다. 계산 효율, 구현 단순성, 학습 안정성 사이의 균형이 잘 잡혀있기 때문입니다. 어느 하나가 압도적으로 뛰어나서가 아니라, 세 가지를 두루 적당히 잘 만족시킨다는 점이 핵심입니다.

PPO는 다른 off-policy method에 비해 hyperparameter에 robust하고, 1st order gradient만 사용하므로 Isaac Sim과 같은 거대한 병렬 simulator로 scale이 가능합니다. 또 안정성이 좋기 때문에 LLM의 RLHF 파이프라인으로도 활용됩니다.
