---
title: "[RL] PPO (2)"
date: 2026-06-03T00:57:49+09:00
categories: ["강화학습"]
tags: []
summary: "이번 단원에서는 PPO를 배우기 위한 재료인 GAE와 PPO의 조상격인 TRPO를 배웁니다. 이전 단원에서 Importance Sampling 및 근사를 통해 off-policy learning을 가능하게 했습니다. Old policy에서 모은 trajectory를 통해 현재…"
canonicalURL: "https://velog.io/@sybyrr/RL-PPO-2"
---

> PPO (2) : GAE & TRPO

이번 단원에서는 PPO를 배우기 위한 재료인 GAE와 PPO의 조상격인 TRPO를 배웁니다.



## 1. GAE

#### Motivation
이전 단원에서 Importance Sampling 및 근사를 통해 off-policy learning을 가능하게 했습니다. Old policy에서 모은 trajectory를 통해 현재 policy를 optimize할 수 있게 되었죠.

하지만 이렇게 재사용이 가능하더라도, advantage 추정치 자체가 noisy하다면 학습이 실패하기 쉽습니다. 

$$
J(\pi') - J(\pi) \approx \frac{1}{1-\gamma} \mathbb{E}_{s \sim d^\pi,\, a \sim \pi}\left[\frac{\pi'(a|s)}{\pi(a|s)} A^\pi(s, a)\right]
$$

특히 trajectory 전체의 reward 합을 이용해 계산하는 Monte Carlo(MC) return은 bias가 없지만 큰 variance를 가집니다. time step에 따라 environment의 stochasticity가 누적되는데, 그 과정에서 얻은 값을 아무런 장치 없이 그대로 쓰기 때문입니다. IS ratio가 가끔 극단적으로 커질 때 그 variance는 더욱 증폭됩니다.

$$
\hat{A}_t^{(\infty)} = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots - V(s_t)
$$

이전 Actor-Critic 알고리즘에서는 1-step return(TD)와 monte carlo return(MC) 사이의 n-step return을 적절히 사용함으로써 해결했습니다.

$$
\hat{A}_t^{(1)} = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

$$
\hat{A}_t^{(2)} = r_t + \gamma r_{t+1} + \gamma^2 V(s_{t+2}) - V(s_t)
$$

$$
\hat{A}_t^{(\infty)} = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots - V(s_t)
$$

여기서 n이 작을수록 bias는 커지지만 variance가 줄어들고, n이 커질수록 bias는 줄어들지만 variance가 커집니다. 

GAE는 좀 다른 방식을 사용하는데요, 모든 가능한 n-step return을 가중평균해버립니다.

#### Definition

$$
\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

먼저 $\delta_t^V$를 TD error로 정의합니다. 이러면 n-step advantage가 TD error의 합으로 깔끔하게 표현됩니다.

$$
\hat{A}_t^{(1)} = \delta_t^V
$$
$$
\hat{A}_t^{(2)} = \delta_t^V + \gamma \delta_{t+1}^V
$$
$$
\hat{A}_t^{(k)} = \sum_{l=0}^{k-1} \gamma^l \delta_{t+l}^V
$$

이제 아까 말한 대로 k-step return을 가중치와 함께 모두 합쳐봅니다.

$$
\begin{aligned}
\hat{A}_t^{GAE(\gamma,\lambda)} &= (1-\lambda)(\hat{A}_t^{(1)} + \lambda \hat{A}_t^{(2)} + \lambda^2 \hat{A}_t^{(3)} + \ldots) \\
&= (1-\lambda)(\delta_t^V + \lambda(\delta_t^V + \gamma \delta_{t+1}^V) + \lambda^2(\delta_t^V + \gamma \delta_{t+1}^V + \gamma^2 \delta_{t+2}^V) + \ldots)
\end{aligned}
$$

GAE는 decay factor $\lambda$만으로 bias와 variance의 trade-off를 조절합니다. 

$\lambda$가 1에 가까워질수록 k가 큰 항들이 효력을 발휘해 실제 trajectory의 reward $r$을 많이 활용하게 됩니다. 앞서 k가 큰 항들은 실제 reward에 가까워진다고 했으니, 이는 Monte Carlo return에 가까워집니다. Bias가 적지만 variance가 높죠.

반면에 $\lambda$가 0에 가까워진다면 k가 큰 항들의 효과가 작아져 1-step return(TD)처럼 변합니다. value function $V$에 많이 의존함으로써 variance가 적지만 bias가 크죠.

쉽게 말해서, $\lambda^{k-1}$은 k-step return을 얼마나 신뢰할 것인가를 나타냅니다. 정의에 따라서 k가 커질수록 미래 상황이니 variance가 높아 그 '신뢰'를 작게 하지만, $\lambda$를 키울수록 미래 상황에 상대적으로 신뢰를 더 많이 주는 겁니다. 보통 0.95에서 0.99 사이의 값으로 정한다고 합니다.

이때 식 가장 앞에 붙는 $1-\lambda$는 수학적으로 모든 항의 가중치들이 분포를 이루도록 조정하는 normalizing constant입니다.

위 식을 정리하면 놀랍도록 깔끔한 식이 나옵니다.

$$
\hat{A}_t^{GAE(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}^V
$$

이렇게 GAE를 이용해 advantage의 분산을 줄여주면 IS ratio와 곱해지더라도 통제 가능한 수준으로 유지됩니다. 

## 2. TRPO

#### Motivation

이제 old policy에서 뽑은 trajectory로 gradient를 계산하는 방법까지 알았습니다. 그런데 실제로 implement해보면 몇 가지 이슈가 발생합니다.

- Gradient는 first-order approximation이므로, 곡률 정보를 포함하고 있지 않다. 
- state/action space가 클수록 분산이 폭발한다.
- step size가 여전히 parameter $\theta$에 관한 것이고, policy에 대한 것이 아니다.
- step size가 작으면 수렴이 느리고, 너무 크면 학습이 망가지기 쉽다.

핵심은 세 번째입니다. 저번 단원에서 말했던 distance discrepancy 문제죠. 우리는 아직까지도 policy의 변화량을 조절하는 법을 배우지 못했습니다.


#### Definition

<p align="center">
  <img src="01.png" width="400">
</p>

TRPO는 쉽게 말하자면 '우리가 control하기 쉬운 trust region을 정의해두고, 그 안에서만 움직이는 것'입니다. 함수 전체의 모양은 몰라도, 근사가 유효한 범위 내에서 최대한 큰 step을 가자는 거죠.

>TRPO (Trust Region Policy Optimization) is an iterative policy gradient algorithm that ensures monotonic performance improvement by constraining the policy update to a "Trust Region" defined by a maximum KL-divergence between the old and new policies.

TRPO는 세 가지의 성질을 가집니다.

- Policy update를 'constrained optimization problem'으로 본다. 따라서 new policy는 trust region 안에 존재하며 이전 단원에서 다루었던 근사의 validity를 보장한다.
- Fisher Information matrix를 사용해 adaptive 2nd order step size를 적용한다. 따라서 policy space에서의 constraint를 만족하는, parameter space에서의 최대 step size를 자동으로 결정한다.
- Monotonic improvement를 보장함으로써 collapse에 대한 우려를 완화한다.

우선 수학적으로 relative performance bounds 덕분에 일정 KL divergence 내에서 surrogate objective를 maximize하면 monotonic improvement를 보장합니다. 그 전제 하에서 TRPO는 다음 optimization problem을 해결합니다.

$$
\theta_{k+1} = \arg\max_{\theta} \mathcal{L}(\theta_k, \theta) \quad \text{s.t.} \quad D_{KL}(\pi_\theta \| \pi_{\theta_k}) \leq \delta
$$

$$
\mathcal{L}(\theta_k, \theta) = \mathbb{E}_{s, a \sim \pi_{\theta_k}} \left[ \frac{\pi_\theta(a|s)}{\pi_{\theta_k}(a|s)} A_{\pi_{\theta_k}}(s, a) \right]
$$

이때 이전에 보았던 new policy와 old policy 간 성능 차이의 근사치를 loss로 사용합니다.

#### Sum up

정리하자면, 우리가 optimize하고 싶은 것은 performance difference lemma에서 도출된 surrogate objective $\mathcal{L}_\pi$였습니다. IS 덕분에 old policy에서 모은 data로 계산할 수 있게 되었죠.

하지만 $J(\pi')-J(\pi) \approx \mathcal{L_\pi}(\pi')$로의 근사는 new policy와 old policy가 가까울 때만 성립했습니다. 그래서 TRPO는 KL divergence 제약 $\bar{D}_{KL} \leq \delta$를 명시적으로 추가해 safe update를 위한 trust region을 만들었습니다.

이렇게 생긴 constrained optimization 문제를 풀기 위해서, TRPO는 KL의 2nd order derivative를 사용합니다. 1st order와 달리 policy space의 curvature 정보를 포함하므로 제약 조건을 벗어나지 않는 선에서 최적의 step size를 자동으로 결정합니다.

따라서 TRPO는 vanilla PG와 달리 policy space 내에서 step을 가져갈 수 있게 되었고, distance discrepancy 문제를 해결했습니다. 나아가 수학적으로 monotonic improvement를 보장해 collapse를 방지합니다.

Claude가 정리한 vanilla PG와 TRPO의 차이를 첨부합니다.

![](02.png)

TRPO는 vanilla PG보다는 data efficiency가 좋지만, mini-batch update가 불가능하다는 치명적인 단점이 있습니다. 그걸 해결한 알고리즘이 다음 시간에 배울 PPO입니다.
