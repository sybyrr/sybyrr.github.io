---
title: "[RL] 4강. Reward and Policy"
date: 2026-03-16T17:30:44+09:00
categories: ["강화학습"]
tags: []
summary: "이번에는 Reward의 기댓값을 계산하는 법, discount factor와 model별 policy를 알아보겠습니다. Reward의 정의는 step t에서 agent가 얼마나 잘 하고 있는지 알려주는 피드백으로, scalar 값입니다. 앞서 agent는 cumulative sum…"
canonicalURL: "https://velog.io/@sybyrr/RL-4강.-Reward-and-Policy"
---

> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다.

이번에는 Reward의 기댓값을 계산하는 법, discount factor와 model별 policy를 알아보겠습니다.

## 1. Reward

Reward의 정의는 step t에서 agent가 얼마나 잘 하고 있는지 알려주는 피드백으로, scalar 값입니다. 앞서 agent는 cumulative sum of rewards를 최대화하는 것이 목표라고 했는데요, task마다 reward가 주어지는 시점이 다르므로 여러 종류의 reward function이 사용됩니다.

$$
R = R(s), R(s,a), R(s,a,s')
$$

예를 들어 바둑 같은 경우는 매 step에서 얼마나 잘했는지 알기 힘들기 때문에, 게임이 끝나야만 reward를 줄 수 있습니다. 반면 탁구 게임은 매 step마다 즉각적으로 결과가 나오기 때문에, 매번 reward를 줄 수 있죠.

MDP에서는 특정 state에서 어떤 action을 취했다고 해서 다음 state가 결정되어 있지 않고 stochastic한 움직임을 보이므로 각 state에서의 reward는 기댓값으로 계산하게 됩니다.

![](01.png)

---

## 2. Discount Factor

Return $G_t$는 step t 이후 미래에 받을 보상들을 현재 가치로 환산한 총합입니다.

$$
G_t = R_{t+1}+\gamma R_{t+2}+\gamma^2 R_{t+3}+...=\sum_{k=0}^{\infty} \gamma^k R_{t+k+1}
$$

이때 future reward에 0에서 1 사이의 값인 discount factor가 붙게 되는데, 이는 t에서 뒤로 갈수록 reward가 불확실하기 때문입니다. 또 게임이 끝나지 않는다면 reward가 무한대로 발산하므로 계산하기 힘들다는 이유도 있습니다.

---
## 3. Policy

Policy는 state가 주어졌을 때 reward를 최대화하기 위해서 어떤 action을 취할지를 나타낸 가이드라인입니다. 

만약 $P$가 주어진 known MDP라면, dynamic programming을 통해 deterministic optimal policy $\pi^*$를 구할 수 있습니다. 이때는 특정 state에서의 policy가 단일 action으로 나타납니다.

만약 $P$가 주어지지 않은 unknown MDP라면, reinforcement learning을 통해 풀어야 하는데, 이때는 policy가 action을 선택할 확률분포로 나타나므로 stochastic policy를 사용합니다. 

$$
\pi(a|s)=P(A_t=a|S_t=s)  
$$

이걸 구현하는 방법 중 하나가 $\epsilon$-greedy policy입니다. 이는 $1-\epsilon$의 확률로는 optimal action을 선택하고 $\epsilon$의 확률로는 랜덤한 다른 action을 선택하는 것입니다.

이전에 말했듯이, unknown MDP에서는 sample data를 이용해 $P$를 계산해야 합니다. 하지만 sample data가 제한적이라면 계산된 $P$가 ground truth가 아닐 수 있죠. 그래서 현재 계산된 optimal value가 아닌 다른 action에도 작은 확률을 부여하여 선택될 여지를 남겨주는 것입니다.

<p align="center">
  <img src="02.png" width="300">
</p>
