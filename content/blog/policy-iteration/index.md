---
title: "[RL] 9강 Policy Iteration"
date: 2026-03-22T22:29:36+09:00
categories: ["강화학습"]
tags: []
summary: "Policy Iteration은 Bellman Expectation Equation을 기반으로 Policy Evaluation과 Policy Improvement의 두 과정을 반복합니다. 전체적인 진행 과정을 먼저 살펴보겠습니다. 먼저 랜덤 policy에 대해 v-value를 계산한…"
canonicalURL: "https://velog.io/@sybyrr/RL-9강-Policy-Iteration"
---

> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다.

Policy Iteration은 Bellman Expectation Equation을 기반으로 Policy Evaluation과 Policy Improvement의 두 과정을 반복합니다.

전체적인 진행 과정을 먼저 살펴보겠습니다. 먼저 랜덤 policy에 대해 v-value를 계산한 뒤(1) 이를 이용해 새로운 policy를 찾습니다(2). 이를 반복하면서 점차 optimal policy에 다가갑니다.

## 1. Policy Evaluation

Policy Evaluation 단계에서는 bellman expectation equation을 이용해 v-value를 찾습니다. 중요한 점은 policy를 고정해두고 v-value를 찾기 때문에 value iteraion에서 쓰던 maximum operator가 사라졌다는 점입니다.

$$
V_{k+1}(s) \leftarrow \sum_{s', r} p(s', r | s, \pi(s)) [r + \gamma V_k(s')]
$$

즉 현재 state와 현재 policy가 주어졌을 때, 이를 기반으로 각 state의 value function을 수렴할 때까지 계속해서 update합니다.

하나의 action만 고려하니까 계산복잡도가 $O(S^2)$로 줄어들었습니다. 이는 Policy iteration을 Value iteration보다 더 빠르게 만들어주는 핵심 요소 중 하나에요.

## 2. Policy Improvement

Policy Improvement 단계에서는 policy evaluation 단계에서 구해둔 v-value를 사용해 현재 policy를 greedy하게 업데이트합니다.

$$
\pi'(s) = \arg\max_a \sum_{s', r} p(s', r | s, a) [r + \gamma V^\pi(s')] = \arg\max_a Q^\pi(s, a)
$$

이 식도 value iteration과 비슷하지만, 새로운 policy를 구하는 과정이기 때문에 maximum value를 가지는 action을 선택했다는 점과 optimal v-value가 아닌 현재 policy $\pi$를 기반으로 한 v-value를 사용했다는 점이 다릅니다.

Policy Improvement에서 구하는 새로운 policy는 theorem에 의해 언제나 $\pi'\ge\pi$입니다.

$$
V^\pi(s) \le Q^\pi(s, \pi'(s))
$$

사실 생각해보면 당연한게, 우리는 앞서 $\pi'$에서 maximum q-value를 가지는 action을 골랐습니다. 이 theorem에 의해 policy iteration은 언제나 optimal policy를 찾을 수 있음이 보장됩니다.

만약 $V^{\pi'}(s) = V^\pi(s)$라면 기존 정책을 따랐을 때의 가치인 $V^\pi(s)$가 결국 모든 행동 중 1등 행동을 골랐을 때의 가치($\max_a$)와 같다는 뜻이 됩니다. 식으로 쓰면 다음과 같습니다.

$$
V^\pi(s) = \max_a Q^\pi(s, a)=\max_a \sum_{s', r} p(s', r | s, a) [r + \gamma V^\pi(s')]
$$

위 수식은 Bellman optimality equation과 정확히 일치합니다. 따라서 $V^{\pi'}(s) = V^\pi(s)$라면 $\pi$는 optimal policy입니다. 

물론 $V^{\pi'}(s) = V^\pi(s)$라고 해서 policy 자체가 같은 것은 아니지만, 적어도 모든 state에서의 v-value는 같습니다. 즉 optimal policy는 여러 개 존재할 수 있습니다.

![](01.png)

## 3. 정리

알고리즘은 다음 그림과 같습니다.

![](02.png)

2, 3번 절차를 한 번 반복하는 것이 value iteration과 거의 동일한 과정이지만, policy iteration은 다음 두 가지 특징 덕분에 value iteration보다는 빠릅니다.

- $V(s)$를 구할 때 max operation을 취하지 않으므로(deterministic policy를 사용하므로) 계산이 더 빠르다.
- policy가 더 이상 improve되지 않으면 멈춘다.
