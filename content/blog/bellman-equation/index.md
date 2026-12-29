---
title: "[RL] 5, 6강 Bellman Equation"
date: 2026-03-21T01:00:00+09:00
categories: ["강화학습"]
tags: []
summary: "주어진 환경 안에서 agent가 현재 state에서 특정한 action을 선택할 때, 어떤 action을 취했는지에 따라 reward가 주어지게 되는데, 그 reward를 최대화하는 방향으로 policy를 학습합니다. 이것이 이제부터 배울 DP와 RL의 핵심입니다. 컴퓨터가…"
canonicalURL: "https://velog.io/@sybyrr/RL-5-6강-Bellman-Equation"
---

> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다.

주어진 환경 안에서 agent가 현재 state에서 특정한 action을 선택할 때, 어떤 action을 취했는지에 따라 reward가 주어지게 되는데, 그 reward를 최대화하는 방향으로 policy를 학습합니다. 이것이 이제부터 배울 DP와 RL의 핵심입니다.

컴퓨터가 policy를 잘 배울 수 있도록 문제 상황을 수학적으로 깔끔하게 표현한 것이 지금까지 배운 MDP였고, 이 MDP를 풀기 위해 필요한 가장 기초적인 개념이 value function입니다. Value function을 쉽게 계산하기 위해서는 Bellman Equation을 배워야 합니다.

## 1. Value Function

Value Function은 각 state s가 얼마나 좋은지 평가해주는 함수입니다. 더 자세히 말하면, state s에서 policy $\pi$를 따랐을 때 여러 episode가 나올 텐데 이 여러 episode들에서 얻을 수 있는 return의 기댓값을 측정합니다. Value function의 값이 클수록 해당 state 또는 action에서 받을 수 있는 보상은 더 커지죠.

Value Function에는 두 가지가 있습니다. 첫 번째는 V-value라고 부르는 state-value function입니다. 

$$
\text{how good is to be in state s}
$$

$$
v_\pi(s)=E_\pi[G_t|S_t=s]
$$

즉, 어떤 state s에서 얻을 수 있는 return의 기댓값입니다. 기댓값을 구할 때는 여러 episode의 확률에다가 해당 episode에서의 return을 곱한 후 더해줍니다. 물론 return에는 discount factor가 포함되어 있습니다.

$$
v_\pi(s)=p_1G_t^1+p_2G_t^2+...
$$

두 번째는 Q-value라고 부르는 Action-value function입니다. 

$$
\text{how good is to take action a in state s}
$$

$$
q_\pi(s.a)=E_\pi[G_t|S_t=s,A_t=a]
$$

여기서는 특정 state뿐 아니라 그 state에서 취할 action까지 고정되어 있습니다. 그래서 그 이후에 나오는 episode들만 고려하는 겁니다. Q-value와 V-value의 관계식은 다음과 같습니다.

$$
v_\pi(s)=\sum_a\pi(a|s)q_\pi(s,a)
$$

$\pi(a|s)$는 s에서 a를 선택할 확률입니다.

Q-value는 action까지 정해놓고 계산하기 때문에 V-value와 달리 어떤 action이 더 좋은 선택인지 바로 비교할 수 있습니다. 즉 policy를 결정하기 더 용이합니다. 하지만 state, action 쌍에 대해서 계산해야 하므로 state를 고정해두고 계산하는 V-value보다 계산량이 더 많습니다.

참고로 앞으로 배울 DP는 $\pi(a|s)$와 $p(s'|s,a)$를 이미 알고 있기 때문에 이를 토대로 직접 $E_\pi$를 계산합니다. 따라서 모든 state 또는 state-action pair에 대해 value function을 계산해야 하는데, 실제로는 state-action pair가 너무 많으니까 Q-value를 거의 사용하지 않습니다. 반면에 RL은 transition probability를 미리 알 수 없으므로 random sample만을 이용해 expectation의 추정치를 계산합니다. Random sample은 real world보다 더 작으므로, state-action pair을 가지고도 계산할 수 있습니다.

## 2. Bellman Equation

V-value의 식을 다시 보면, 모든 episode의 return을 알고 있어야 계산할 수 있습니다. 모든 episode의 끝을 알고 있어야 한다는 거죠. 

Bellman equation은 $v_\pi(s)$를 immediate reward와 next state의 discounted V-value인 $\gamma v_\pi(S_{t+1})$로 다시 정의합니다. 

$$
v_\pi(s)=E_\pi[G_t|S_t=s]=\sum_a \pi(a|s) \sum_{s', r} p(s', r | s, a) \left[ r + \gamma v_\pi(s') \right]
$$

$r$이 바로 immediate reward입니다. 수식으로 보면 현재의 state의 가치는, $s$에서 $s'$로 이동했을 때 얻는 보상 $r$에다가 $s'$ 도착 이후에 얻는 보상을 합친 값입니다. $s'$은 미래 시점이므로, discount factor $\gamma$가 적용되었습니다.

Q-value에 대한 식은 다음과 같습니다. 위의 식에서 action에 대한 선택 과정을 제거하고 value function을 Q-value로 바꾼 것입니다.

$$
q_\pi(s, a)=E_\pi[G_t | S_t = s, A_t = a] =\sum_{s', r} p(s', r | s, a) [r +\gamma v_\pi(s')]
$$

이렇게 재귀적인 식으로 바꾼다면 계산이 훨씬 편해지겠죠? 전체 return인 $G_t$를 알지 못하더라도 $R_{t+1}$과 $S_{t+1}$만으로 충분합니다. Episode가 끝나지 않아도 계산이 가능한 것이죠.

가장 큰 값을 가지는 value function을 $v_*(s)$ 또는 $q_*(s,a)$로 표현하고, optimal value function이라고 합니다. 또 우리의 궁극적인 목표인 optimal policy는 $\pi^*$로 표현합니다. 

## 3. Optimal quantities

Optimal V-value는 s에서 시작해 계속해서 최적의 선택을 했을 때 기대되는 return 값입니다.

$$
v_*(s) = \underset{a}{\max} \, q_*(s, a) 
$$

이는 기본 bellman equation에서 기댓값 대신 모든 action들의 Q-value를 비교한 후, 가장 큰 Q-value를 선택한 것입니다.


Optimal Q-value는 s에서 action a를 취한 후 계속해서 최적의 선택을 했을 때 기대되는 return 값입니다.

$$
q_*(s, a) = \sum_{s', r} p(s', r | s, a) [ r + \gamma v_*(s')]
$$

이는 기본 bellman equation에서 policy $\pi$ 대신 optimal policy를 선택한 것입니다. 특정 action을 정해두었으므로 $\sum_a \pi(a|s)$가 사라졌네요.


Optimal policy란 모든 state 또는 state-action pair에서 value function의 값이 다른 어떤 policy보다 항상 큰 policy입니다. 다시 말해서 언제나 가장 큰 q-value를 가지는 action a를 선택하는 방식이죠. MDP에서는 deterministic optimal policy가 항상 존재합니다.

$$\pi_*(a|s) = \begin{cases} 1 & \text{if } a = \underset{a}{\arg\max} \, q_*(s, a) \\ 0 & \text{otherwise} \end{cases}
$$

참고로 V-value와 Q-value의 식을 자세히 다시 보면, Q-value는 이미 특정 state-action에 대한 가치를 계산해둔 값이므로, Q-value를 통해 state s의 V-value를 쉽게 도출할 수 있습니다. 하지만 V-value로부터 Q-value를 도출하기 위해서는 transition probability를 알아야 하죠. 만약 transition probability를 알고 있는 model-based 환경이라면 Q-value를 계산하든, V-value를 계산하든 optimal policy를 알 수 있습니다. 하지만 transition probability를 모르는 model-free 환경에서는 Q-value를 먼저 추정해야 optimal policy를 찾을 수 있습니다.

다음 강의부터는 본격적으로 MDP를 어떻게 풀지 살펴보겠습니다.
