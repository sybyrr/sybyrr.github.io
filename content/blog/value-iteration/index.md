---
title: "[RL] 8강 Value Iteration"
date: 2026-03-21T23:57:30+09:00
categories: ["강화학습"]
tags: []
summary: "Value Iteration은 DP의 한 방법으로, Bellman Optimality Equation을 이용합니다. 참고로 다음 시간에 다룰 Policy Iteration은 Bellman Expectation Equation을 이용한다고 하네요. Dynamic…"
canonicalURL: "https://velog.io/@sybyrr/RL-8강-Value-Iteration"
---

> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다.

## 1. Value Iteration

Value Iteration은 DP의 한 방법으로, Bellman Optimality Equation을 이용합니다. 

$$
v_*(s) = \max_a \sum_{s', r} p(s', r | s, a) \left[ r + \gamma v_*(s') \right]
$$

참고로 다음 시간에 다룰 Policy Iteration은 Bellman Expectation Equation을 이용한다고 하네요. 

Dynamic Programming에서는 Bellman Optimality Equation을 변형한 estimator 식을 사용합니다. 이전 v-vlaue 예측값을 이용해 현재 v-value 값을 업데이트하는데요, 이 방식을 bootstrapping이라고도 합니다.

$$
V_{k+1}(s) \leftarrow \max_a \sum_{s', r} p(s', r | s, a) \left[ r + \gamma V_k(s') \right]
$$

쉽게 말해 이번 state에서 취할 수 있는 action들의 경우의 수를 모두 확인합니다. 그리고 다음 state들의 가치를 계산할 때에는 immediate reward 및 지금까지 계산해둔 value function을 이용합니다. 이 과정을 수렴할 때까지 반복하면 Bellman Optimality Equation을 만족하는 $V_*(s)$가 나오고, 이걸 이용해 optimal policy를 구하게 됩니다. 

참고로 위 식이 수렴함은 널리 알려진 사실이므로, 수업에서 따로 증명을 하지는 않았습니다.

![](01.png)

알고리즘은 강성구 교수님의 COSE361 인공지능 수업 슬라이드를 캡쳐했습니다. 여기서 $\epsilon$은 hyperparameter입니다.



![](02.png)

위 예시를 이용해 계산해보면 식이 좀 더 와닿습니다. Model-based MDP이므로 transition probability 및 immediate reward를 모두 알고 있다는 점에 유의하세요. 식에서 보면, $p(s', r | s, a)$와 $r$을 모두 알고 있습니다.

물론 위 예시에서는 계산의 편의를 위해 discount factor를 1로 설정하였으므로 수렴하지는 않습니다. 만약 $\gamma$가 1보다 작다면 언젠간 수렴할 겁니다. 

Value Iteration은 두 가지 단점이 있습니다. 

> Policy often converges long before the values converge

위 예시에서 계산해 보면 알겠지만, 현재 state가 cool일 때는 'Fast' action을 취하는 것이, 현재 state가 warm일 때는 'Slow' action을 취하는 것이 무조건 유리합니다. 이건 극단적인 예시이긴 하지만, 대부분의 경우에서 이렇게 v vlaue가 수렴하기 한참 전에 optimal policy가 결정된다고 합니다. 필요 이상으로 많은 계산을 하는 거죠.

> $O(S^2A)$ per iteration and needs many iterations to converge

Value iteration의 estimator는 각 step마다 모든 state에 대해 v-value를 계산하고, 각 state마다 모든 action 및 next state에 대해서도 계산해야 합니다. State 및 action의 개수가 많아지면 많아질수록 계산량이 엄청나게 증가하겠죠.

위 두 가지 단점을 보완한 것이 다음 시간에 알아볼 Policy Iteration입니다.
