---
title: "[RL] PPO (1)"
date: 2026-05-24T02:13:51+09:00
categories: ["강화학습"]
tags: []
summary: "Policy Gradient는 policy 자체를 parameterize하여 expected return을 최대화하는 알고리즘입니다. DQN에 비해 continuous action space에서도 작동할 수 있다는 장점이 있지만, 다음 두 가지 구조적인 한계가 있습니다. 따라서…"
canonicalURL: "https://velog.io/@sybyrr/RL-PPO-1"
---

>강화학습 PPO (1) : Problems in PG, Policy Performance Bounds

## 1. Problems with Policy Gradients

Policy Gradient는 policy 자체를 parameterize하여 expected return을 최대화하는 알고리즘입니다. 

$$
\max_\theta J(\pi_\theta) \doteq \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{\infty} \gamma^t r_t\right]
$$

$$
g = \nabla_\theta J(\pi_\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{\infty} \gamma^t \nabla_\theta \log \pi_\theta(a_t|s_t) A^{\pi_\theta}(s_t, a_t)\right]
$$

DQN에 비해 continuous action space에서도 작동할 수 있다는 장점이 있지만, 다음 두 가지 구조적인 한계가 있습니다.

- Bad Sample efficiency 
- Distance discrepancy

#### Bad Sample Efficiency 

DQN과 달리 PG는 replay buffer를 쓸 수 없습니다. 위 식에서 볼 수 있듯이, PG의 gradient는 현재 policy $\pi_{\theta}$의 분포에 대한 기댓값으로 정의되기 때문입니다(on-policy). 다시 말해, 이론상 업데이트에 사용할 trajectory들은 모두 '현재 policy'에서 뽑아야 합니다. 

만약 한 step 이동해 $\theta$가 바뀌었다면, 이전에 뽑은 trajectory들은 모두 과거의 sample이 되죠. 그래서 다시 사용할 수 없습니다. 반면 DQN은 policy가 아닌 각 state에서의 Q function을 학습하므로, 어떤 policy에서 뽑았든 상관없이 update에 사용할 수 있습니다. $Q^*$는 환경 고유의 함수이거든요. 

#### Distance Discrepancy

PG에서, policy를 직접 optimize하기 위해 policy를 $\theta$로 parameterize했죠. 그리고 $\theta$를 움직여가면서 optima를 찾으려고 노력했습니다. 

다만 $\theta$를 일정 거리만큼 움직였을 때 policy $\pi$가 얼마나 움직이느냐는 $\theta$의 위치마다 다릅니다. 근본적으로 policy space와 parameter space의 curvature가 다르기 때문입니다. policy는 기본적으로 분포이므로 distance metric로 KL divergence를 사용하고, parameter는 vector이므로 euclidean distance를 distance metric으로 사용합니다. 

따라서 gradient ascent 당시에 고정된 learning rate를 사용해도, parameter space에서의 거리를 조절할 뿐 policy space에서의 거리를 조절하기는 어렵습니다. 

물론 이 문제는 supervised learning에서도 발생하지만, RL에서는 더 큰 문제가 됩니다. 한 번 $\theta$가 잘못 움직여서 policy가 망가지면, 망가진 policy를 통해 data를 생성하게 되고, 그걸로 학습한 policy는 더 망가집니다. 즉 data의 생성이 model 자체에 달려 있어서 $\theta$를 한 번 움직일 때마다 신중해야 합니다.

step size를 잘 조정하기 위한 방법으로 Adam이나 advantage normalization과 같은 trick들을 떠올릴 수 있겠지만, 역시 $\theta$ space에서만 작동하고, policy space에서의 변화량을 통제하기는 어렵습니다. 

따라서 parameter space가 아닌 policy space에서의 거리를 반영하는 방법이 필요합니다. PPO의 기본 아이디어가 여기서 출발하는데요, policy space 상에서 우리가 정해둔 양보다 더 많이 움직일 수 없게 하는 것입니다.

## 2. Policy Performance Bounds

$\theta$ space만으로 policy space에서의 step size를 통제하기 어려우니까, 발상을 바꿔서 두 policy 의 성능 차이를 직접 비교해보기로 합니다. 

그게 바로 performance difference lemma입니다. 성능 차이는 각 policy를 끝까지 따랐을 때의 expected return 차이로 정의됩니다.

>for any policies $\pi$, $\pi'$,
>$$ J(\pi') - J(\pi) = \mathbb{E}_{\tau \sim \pi'}\left[\sum_t \gamma^t A^\pi(s_t, a_t)\right] $$

식을 자세히 살펴보면, 두 policy의 성능 차이를 old policy $\pi$의 advantage 합으로 표현했습니다. 이 식에서 advantage는 $Q^\pi(s,\pi'(a))-V^\pi(s)$로 정의되므로, 's에서 $\pi'$를 따르는 action 하나 수행 후 다시 $\pi$를 따랐을 때 생기는 이득'을 전체 시점에 대해 누적한 것입니다. 

즉, 평가에 사용되는 trajectory는 new policy $\pi'$에서 sample됩니다. 따라서 각 state에서 new policy가 고른 action이 old policy 기준 평균보다 얼마나 좋은지를 모두 더하면 성능 차이가 됩니다.

하지만 old policy를 개선하려는 시점에서는 new policy가 완전한 형태로 존재하지 않습니다. 아직 old policy와 같은 형태로 initialize되어있을 뿐이죠. 우리가 찾으려는 '대상'인 new policy에서 trajectory를 뽑아야 계산 가능하기 때문에 이 식은 아직 현실적으로 쓸 수 없습니다.

따라서 우리가 가지고 있는 old policy에서 뽑은 trajectory로 성능 차이를 계산할 수 있도록 식을 변환해야 합니다.
>
>$$ J(\pi') - J(\pi) = \frac{1}{1-\gamma} \mathbb{E}_{s \sim d^{\pi'},\, a \sim \pi'}\left[A^\pi(s, a)\right] = \frac{1}{1-\gamma} \sum_s d^{\pi'}(s) \sum_a \pi'(a|s) A^\pi(s, a) $$
>where
>$$ d^\pi(s) = (1-\gamma) \sum_{t=0}^{\infty} \gamma^t P(s_t = s | \pi) $$

먼저 원래 식을 기댓값으로 정리하면, state는 $d^{\pi'}$에서, action은 $\pi'$에서 sample하게 됩니다. $d^\pi$는 discounted future state distribution으로, policy $\pi$를 따를 때, discount를 고려해 state s를 얼마나 많이 방문하는가를 나타냅니다. 

여기서 action에 대해 importance sampling trick를 적용해봅시다.

$$
J(\pi') - J(\pi) = \frac{1}{1-\gamma} \sum_s d^{\pi'}(s) \sum_a \pi(a|s) \cdot \frac{\pi'(a|s)}{\pi(a|s)} A^\pi(s, a) = \frac{1}{1-\gamma} \mathbb{E}_{s \sim d^{\pi'},\, a \sim \pi}\left[\frac{\pi'(a|s)}{\pi(a|s)} A^\pi(s, a)\right]
$$

policy가 업데이트되기 전 $\frac{\pi'(a|s)}{\pi(a|s)}$는 1에서 시작하고, gradient가 계산되며 policy가 변화할수록 1에서 멀어집니다. 이 값이 1에서 너무 크게 멀어지게 되면 뒤에서 설명할 근사가 깨지게 됩니다.

어쨌든, 이제 action은 old policy에서 뽑을 수 있지만, state는 여전히 new policy가 필요합니다.

이때 $d^{\pi'}$를 $d^\pi$라고 과감하게 근사해봅시다. 그러면 state, action 모두 old policy에서 뽑을 수 있으므로, sample efficiency가 해결됩니다. off-policy 알고리즘이 되는 거죠.

$$
J(\pi') - J(\pi) \approx \frac{1}{1-\gamma} \mathbb{E}_{s \sim d^\pi,\, a \sim \pi}\left[\frac{\pi'(a|s)}{\pi(a|s)} A^\pi(s, a)\right] \doteq \mathcal{L}_\pi(\pi')
$$

물론 action처럼 수학적으로 정당하게 바꿔준 것이 아니므로, 이 식은 $\pi'$와 $\pi$가 가까울 때만 성립합니다. 즉, 두 policy 간의 KL divergence가 크면 근사의 오차가 크고, KL divergence가 작으면 근사의 오차가 작습니다. 그렇다면 두 policy가 얼마나 가까워야 근사가 잘 작동할까요?

그 조건을 정하기 위해 relative policy bounds를 설정합니다.

$$
\left|J(\pi') - (J(\pi) + \mathcal{L}_\pi(\pi'))\right| \leq C \sqrt{\mathbb{E}_{s \sim d^\pi}\left[D_{KL}(\pi' \| \pi)[s]\right]}
$$

오차의 upper bound는 두 policy의 KL divergence의 제곱근에 비례한다는 것을 나타낸 부등식입니다. $\mathcal{L}_\pi(\pi')$가 커져야 new policy에서 old policy보다 더 큰 성능 향상을 기대할 수 있는데, 동시에 오차는 작아야 근사가 valid합니다. 이 trade-off를 다루면서 학습시키는 방법이 나중에 배울 TRPO와 PPO입니다. 


## 3. Conclusion

우리는 결국 $\theta$ 공간의 거리를 통제하는 어려운 문제를 수학적으로 조작해서 두 policy 간의 KL divergence를 조절하는 비교적 쉬운 문제로 변형했습니다. 

변형된 식에 따르면 sample들을 old policy에서 뽑을 수 있으므로 sample efficiency는 해결되었으나 아직 distance discrepancy는 해결되지 않았습니다. 다만 KL은 직접 계산이 가능하고, policy 간의 거리를 직접적으로 나타내므로 이를 해결할 수 있는 토대를 마련했다고 보면 되겠습니다.
