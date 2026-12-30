---
title: "[RL] 2, 3강. Markov Decision Process"
date: 2026-03-15T17:55:08+09:00
categories: ["강화학습"]
tags: []
summary: "Markov process란 Markov property를 만족시키는 random process입니다. Markov property는 다음과 같습니다. 이걸 식으로 나타내면 다음과 같습니다. 즉 미래 시점의 state를 계산하기 위해서 현재 시점의 state만 필요하다는 것인데요.…"
canonicalURL: "https://velog.io/@sybyrr/RL-2-3강.-Markov-Decision-Process"
---

> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다.

## 1. Markov Property

Random process란 시간에 따라 확률적으로 변화하는 상태나 값을 말하는 random variable들의 집합입니다. 예를 들어 $S_t$는 현재의 state를, $S_{t+1}$는 한 시점만큼 미래의 state를 나타냅니다. 

Markov process란 Markov property를 만족시키는 random process입니다. Markov property는 다음과 같습니다.

$$
\text{"Given the present state $S_t=s$, the future state $S_{t+1}$ doesn't depend on the past states."}
$$

이걸 식으로 나타내면 다음과 같습니다.

$$
P(S_{t+1}=s'|S_t=s) = P(S_{t+1}=s'|S_0=s_0,S_1=s_1, ... ,S_t=s)
$$

즉 미래 시점의 state를 계산하기 위해서 현재 시점의 state만 필요하다는 것인데요.

![](01.jpg)

일반적으로는 어떤 사건이 일어날 때 이전에 일어난 모든 사건들의 time stamp를 알고 있어야 미래를 예측할 수 있습니다. 만약 공이 계속해서 오른쪽으로 움직이고 있다면 미래에도 오른쪽으로 움직일 것이라고 예측 가능한 것처럼요. 

하지만 만약 질량이 매우 작아서 관성을 무시할 만한 미세먼지 입자라면 과거 시점이 모두 주어졌더라도 미래 state에게 영향을 주지 않겠죠. 오직 현재 시점만이 다음 state를 예측하는 데에 사용할 수 있습니다. 이걸 Brownian Motion이라고 하는데, 대표적인 markov process입니다. 

Markov process의 장점은 $s_0$에서 $s_{t-1}$까지 기록하지 않아도 $P(S_{t+1}=s'|S_t=s)$를 계산할 수 있다는 점입니다. 만약 과거 시점을 모두 기록해야 한다면 마지막 step으로 갈수록 메모리 사용량이 엄청나겠네요.

여기서 $P(S_{t+1}=s'|S_t=s)$는 'state transition probability'라고 합니다. $s$에서 $s'$로 갈 때의 확률값을 나타냅니다. 보통 random process는 State space와 Transition probability로 이루어져 있습니다. 

$$
\text{Markov process} = \text{tuple} (S,P)
$$

![](02.png)

---

## 2. Markov Decision Process

앞서 Markov process는 State space $S$와 Transition probability $P$로 구성되어 있다고 했는데요, Markov Decision Process는 여기서 Action space $A$와 reward function $R$, discount factor $\gamma$가 추가됩니다. Discout factor에 대해서는 다음 시간에 알아보겠습니다.

$$
\text{Markov Decision process} = \text{tuple} (S,A,P,R,\gamma)
$$

![](03.png)

위 그림을 예시로 들자면, $s_0$에서 $a_1$이라는 action을 취했을 때 $s_1$으로 갈 수 있는 transition probability는 0.3입니다. 또 $s_1$에서 $a_1$이라는 action을 취했을 때 $s_2$에 도착했다면, 그에 따른 reward는 +1입니다. 

즉 특정 state에서 다른 state로 가기 위해서는 'action'을 취해야 하고, 그에 따른 'reward'가 주어집니다.

MDP에서는 action이라는 개념이 추가되었으므로 state transition probability를 $P(S_{t+1}=s'|S_t=s,A_t=a)$로 나타냅니다. 보통 $S,A,R$은 이미 정해져 있고, transition probability $P$를 이미 알고 있는지와 모르는지에 따라서 두 가지 종류로 나뉩니다.

- Model-based : $P$를 알고 있는 경우
- Model-free : $P$를 모르는 경우

두 경우에 따라 optimal policy를 찾는 방식이 다릅니다. Model-based MDP는 dynamic programming으로, Model-free MDP는 Reinforcement Learning으로 풀게 됩니다. 우리는 후자를 주로 배우게 될텐데, 간단하게 말하자면 $P$를 모르니까 environment로부터 얻어진 data로 $P$를 대체하여 policy를 계산합니다. 

---

Markov Decision Process(MDP)를 이해하기 위해 grid world에서 로봇이 한 칸씩 움직이는 상황을 가정하겠습니다.

![](04.png)

'Start'에서 시작해, 최종 보상이 주어지는 (4,3) 또는 (4,2)에 도착하면 끝나는 게임입니다. 다만 (2,2)에는 존재할 수 없고, 벽을 뚫고 지나갈 수도 없습니다.

그렇다면 State는 (1,1)부터 (4,3)까지 11개가 있을 거고, action은 {north, south, east, west}의 4개가 있습니다.

Reward는 두 종류로 구성되어 있는데, 먼저 최종적으로 주어지는 +1, -1의 'big rewards'와 1번 action을 취할 때마다 주어지는 'small negative reward c'가 있습니다. 후자는 너무 게임이 오래 지속되는 것을 방지하기 위해 주어진 값입니다.

이때 agent는 언제나 생각한 대로 움직이지 않습니다. 다시 말하면, agent가 북쪽으로 가려고 마음을 먹었더라도(action), 0.8의 확률로 북쪽으로 움직이지만 0.1의 확률로는 서쪽으로, 0.1의 확률로는 동쪽으로 움직입니다. 이걸 noisy movement라고 부르고, randomness를 가지고 있다고 합니다. 즉 policy가 있더라도 여러 개의 episode를 생성할 수 있는 거죠. 

![](05.png)


![](06.png)

만약 위와 같은 하나의 episode가 존재한다면, 최종적으로 5c+1의 reward를 부여받습니다. (3,3)에서 (4,3)으로 움직일 때는 big reward를 받기 때문에 small reward는 주어지지 않음에 유의하세요.

또한 (1,3)에서 (2,3)으로 갈 때 action은 east지만 randomness로 인해 실제로는 south로 움직였습니다.

여기서 agent의 목표는 각 state마다, 최종적인 reward(sum of rewards)의 '기댓값'을 최대화하도록 하는 action을 선택하는 것입니다. 즉 optimal policy $\pi^*$를 찾는 것이 목표입니다. '기댓값'인 이유는 randomness 때문에 episode가 여러 개 존재할 수 있기 때문입니다.

![](07.png)

위 그림은 서로 다른 c값에 따른 optimal policy를 나타낸 것입니다. 자세히 살펴보면 특이한 점을 알 수 있는데, c값이 매우 작으면 게임이 오래 지속되더라도 절대 -1로 끝나지 않도록 policy가 정해지고 c값이 매우 크면 -1에 도달하더라도 절대 게임을 오래 끌지 않습니다. 여기서는 c값이 -0.4일 때가 가장 적합해 보이네요.
