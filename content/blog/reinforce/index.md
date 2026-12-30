---
title: "[RL] 22강 REINFORCE"
date: 2026-04-10T17:15:30+09:00
categories: ["강화학습"]
tags: []
summary: "REINFORCE는 대표적인 PG 알고리즘입니다. PG는 DQN과 달리 policy 자체를 parameterize해서 목적함수인 total reward를 최대화합니다. 알고리즘은 다음의 3단계를 반복합니다. Gradient를 '추정'한다고 하는 이유는 M개의 trajectory로…"
canonicalURL: "https://velog.io/@sybyrr/RL-22강-REINFORCE"
---

> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다.

## 1. REINFORCE

REINFORCE는 대표적인 PG 알고리즘입니다. PG는 DQN과 달리 policy 자체를 parameterize해서 목적함수인 total reward를 최대화합니다. 알고리즘은 다음의 3단계를 반복합니다.

- state s에서 시작해, 현재 policy를 따라 M개의 trajectory 생성
- M개의 trajectory에 대해 목적함수 $J(\theta)$의 gradient 추정
$$
g_\theta := \frac{1}{M} \sum_{i=1}^{M} \left( \sum_{t=0}^{T-1} G_t^{(i)}\, \nabla_\theta \log \pi_\theta\bigl(a_t^{(i)} \mid s_t^{(i)}\bigr) \right) \approx \nabla_\theta J(\theta)
$$

- gradient를 사용해 policy update
$$
\theta := \theta + \alpha g_\theta \approx \theta + \alpha \nabla_\theta J(\theta)
$$

Gradient를 '추정'한다고 하는 이유는 M개의 trajectory로 전체 trajectory의 기댓값을 근사하기 때문입니다. Model-free 상황에서 전체 trajectory를 보기는 힘드니까요.

$$
\text{Objective Function}\;J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[ r(\tau) \right] = \int \pi_\theta(\tau) \, r(\tau) \, d\tau
$$

또 $r(\tau)$ 대신 각 step에서의 discounted return인 $G_t$가 들어간 것을 볼 수 있습니다. $G_t$를 도입하면 시점 t의 action과 무관한 값들을 제거해줌으로써, 불편추정량을 유지하면서도 분산을 줄일 수 있습니다. 이는 수학적으로 증명 가능한 사실입니다.

## 2. REINFORCE with Baseline

REINFORCE는 $r(\tau)$ 대신 $G_t$를 사용했음에도 여전히 분산이 커서 parameter을 안정화시키기 어렵습니다. 각 trajectory마다 return값이 들쭉날쭉해서 좋은 action과 안 좋은 action을 gradient에 정확히 반영하기 힘들기 때문입니다.

예를 들어보겠습니다. $s_1$에서 action $a_{11}$, $a_{12}$를 실행했을 때, 각각 return이 100, 102라고 합시다. 또 같은 batch에서, $s_2$에서 action $a_{21}$, $a_{22}$를 실행했을 때, 각각 return이 3, 5라고 합시다.

$s_1$, $s_2$ 모두에서, 당연히 두 번째 action이 더 좋은 action입니다. 따라서 $a_{12}$과 $a_{22}$가 등장할 확률을 최대화하도록 업데이트합니다. $a_{12}$는 문제가 없는데, $a_{22}$에서 문제가 발생합니다. 앞선 글에서 return값은 얼마나 action을 더 자주 등장하게 할지를 결정한다고 했는데요, $a_{22}$는 return값이 5밖에 되지 않습니다. Scale 차이로 인해 같은 batch에서 $a_{22}$의 업데이트량이 $a_{11}$보다도 훨씬 적은 거죠. 

$a_{22}$는 절대적인 return값이 작으니까 더 적게 update되는 것이 합당하지 않냐고 생각할 수도 있는데요. $s_1$과 $s_2$에서의 action 분포는 독립이고, 독립적으로 최적화되어야 합니다. 다만 network의 parameter $\theta$는 두 state를 공유합니다. $\theta$가 모든 state에서의 policy를 동시에 결정하죠. 즉, 모든 state에 대해 좋은 action을 취해야 좋은 policy가 됩니다. 

$s_1$에서의 gradient와 $s_2$에서의 gradient가 $\theta$에 합쳐져서 업데이트되는 상황에서, $s_1$의 업데이트가 $s_2$의 업데이트를 압도하면 네트워크는 $s_1$에 맞추어서만 학습되고 $s_2$에 대해서는 배우는 것이 없습니다.

이를 해결하기 위해 baseline $b(s_t)$를 도입합니다. 

$$
\nabla_\theta J(\theta) = \nabla_\theta \mathbb{E}_{\pi_\theta}[r(\tau)] = \mathbb{E}_{\pi_\theta}\!\left[\sum_{t=0}^{T-1} \bigl(G_t - b(s_t)\bigr)\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]
$$

이때 $b(s_t)$는 action에 독립인 어떤 함수든 사용 가능합니다. $b(s_t)$를 도입하더라도 gradient의 기댓값은 변하지 않습니다. 즉, 기댓값의 불편추정량이라는 성질을 유지합니다.

일반적으로 baseline은 현재 state의 v-value $V(s)$를 사용합니다. $V(s)$는 정의에 따라 현재 state에서 return의 기댓값이죠.

Gradient는 다음과 같이 변합니다.

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\!\left[\sum_{t=0}^{T-1} \bigl(G_t - V(s_t; \phi)\bigr)\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]
$$

이렇게 하면 위의 예시에서 발생했던 문제를 해결할 수 있습니다. 설명의 편의를 위해, 각 state에서 action이 2개뿐이고 각각 0.5의 확률로 뽑힌다고 하겠습니다.

$a_{12}$는 $102-101=1$만큼 업데이트하고, $a_{22}$는 $5-4=1$만큼 업데이트합니다. 두 action의 return의 평균을 빼주게 되니까, 업데이트량이 합리적으로 바뀝니다.

또, V(s)로 centering을 해주면 상대적으로 나쁜 action인 $a_{11}$과 $a_{21}$은 자연스럽게 음수가 되어 확률이 낮아지는 방향으로 업데이트됩니다. 이 과정에서 학습 signal과 무관한 공통 부분이 제거되므로 분산도 함께 줄어듭니다.

## 3. REINFORCE with Baseline Algorithm

![](01.png)

아까와 바뀐 점은 baseline이 추가되면서 network가 하나 더 필요하다는 것입니다. 이를 위해 다른 CNN encoder를 구현할 필요는 없고, 같은 CNN encoder에서 FC layer의 파라미터만 두 갈래로 나누어주면 됩니다. Dueling DQN처럼요.

Value Network는 실제 return값을 target으로 value의 기댓값과 차이를 최소화하는 regression 문제를 해결하고, PG network는 value network의 output과 return의 차이를 이용해 policy를 업데이트합니다.

이때 $V(s;\phi)$가 PG network의 parameter을 어디로 얼마나 움직일지 결정하는 critic 역할을 하고, $\pi(a|s;\theta)$는 action을 고르는 actor 역할을 합니다. 이게 나중에 나올 actor-critic method의 기반이 됩니다.

참고로 discount factor $\gamma^t$는 구현상에서 필요한 부분이라고만 알아두면 되겠습니다.
