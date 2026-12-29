---
title: "[RL] 17강 DQN (1)"
date: 2026-03-24T20:30:40+09:00
categories: ["강화학습"]
tags: []
summary: "강화학습 교수님 진도가 너무 빠르셔서 얼른 DQN부터 공부하겠습니다; 이 network를 쓸 때의 장점은 모든 state-action pair에 대한 Q-value를 한 번에 고려하지 않아도 된다는 점입니다. 따라서 atari game처럼 연속적인 state space를 가지는…"
canonicalURL: "https://velog.io/@sybyrr/RL-17강-DQN-1"
---

> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다.

강화학습 교수님 진도가 너무 빠르셔서 얼른 DQN부터 공부하겠습니다;

## 1. Deep Q-Network (DQN)

DQN은 Q-learning을 table 방식에서 network 방식으로 바꿔서 좋은 성과를 낸 모델입니다. Atari game을 기반으로 제작되었고, Q-learning과 같이 optimal Q값을 가지는 action을 찾는 것이 목표입니다. 핵심은 특정 state를 input으로 받는 CNN 구조를 사용해 Q-table을 근사한 것인데요, 여느 딥러닝 모델처럼 파라미터 $\theta$를 추정하는 방식입니다. 

![](01.png)

CNN 구조만 떼어서 보면 위 그림과 같습니다. 먼저 $s_t$를 input으로 받습니다. 이때 하나의 화면만이 input으로 주어지면 어디로 움직이는 중인지 파악이 불가능하므로, 4개의 연속된 frame을 input으로 제공합니다.

Input image는 여러 개의 Convolution layer을 지나면서 feature map이 되고, flatten 후 Fully connected layer을 지나 최종 output을 도출합니다. Output은 $s_t$에서 취할 수 있는 모든 action들에 대한 Q-value로 이루어져 있습니다. 이 중에서 가장 큰 Q-value를 가지는 action을 선택하게 됩니다.

이 network를 쓸 때의 장점은 모든 state-action pair에 대한 Q-value를 한 번에 고려하지 않아도 된다는 점입니다. 따라서 atari game처럼 연속적인 state space를 가지는 task에서도 적용할 수 있습니다. 다만 output dimension이 action 수에 따라 결정되기 때문에, 너무 많은 action 수를 가지는 task라면 학습이 어렵습니다.

---

## 2. Naive DQN

Naive DQN에서는 다음의 loss를 줄이려고 노력합니다. $r_{t+1} + \gamma \max_{a} Q(s_{t+1}, a; \theta)$를 target으로 두고 현재 network와의 차이를 minimize하기 위해 MSE loss를 최소화합니다.

$$
L(\theta) = \left[ r_{t+1} + \gamma \max_{a} Q(s_{t+1}, a; \theta) - Q(s_t, a_t; \theta) \right]^2
$$

이때 $r_{t+1}$은 실제 환경에서 주어진 보상이고, $Q(s_{t+1}, a; \theta)$는 q-network에서 도출된 값입니다. GT나 다름없는 $r_{t+1}$이 포함되어 있고, discount factor 덕분에 $Q(s_{t+1}, a; \theta)$의 영향이 줄어들어 network가 아직 부정확하더라도 현재 Q값인 $Q(s_{t}, a_t ; \theta)$보다는 더 나은 추정치가 되죠. Bellman equation의 contraction mapping 성질 덕분에 Q-learning의 업데이트를 반복 적용하면, 초기값이 얼마나 틀렸든 결국 Q*에 수렴한다는 것이 이론적으로 증명되어 있어요. 물론 이건 Q-learning에서의 이야기이고 Q-network를 쓰는 DQN은 엄밀하게 수렴이 보장되어 있지는 않지만 경험적으로 잘 작동합니다.

어쨌든, 이렇게 간단하게 DQN을 구성하면 세 가지 문제가 발생합니다.

- Temporal Correlations : sample들 사이의 상관관계로 학습 불안정
- Non-stationary Targets : target 함수가 계속 움직여서 수렴x
- Atari game의 종류마다 점수 산정 방식이 다름

실제로 naive DQN은 non-linearity조차 없는 linear model보다 성능이 떨어집니다.

![](02.png)



우선 세 번째 문제는 Clipping Reward라는 테크닉으로 해결했습니다. Clipping reward란, 모든 positive reward를 +1로, 모든 negative reward를 -1로 맞추는 것입니다. 이렇게 해서 단일 알고리즘으로 다양한 atari game에 DQN을 적용할 수 있게 되었습니다.

첫 번째 문제는 Experience replay로, 두 번째 문제는 Target network로 해결했는데, 이제 하나씩 다루어보겠습니다.

---

## 3. Experience Replay

만약 agent가 online learning을 하면 어떨까요? 다시 말해, 연결된 state들을 시간 순서대로 하나씩 학습하는 것입니다.

![](03.png)

로봇이 걸으면서 넘어지지 않으면 positive reward를, 넘어지면 negetive reward를 받는다고 하겠습니다. 또 로봇이 처음에는 잘 걷고 있다가 $s_t$로 가면서 점점 기울어지고 $s_{t+1}$에서 넘어진다고 생각해보겠습니다. 

만약 시간 순서대로 사건을 처리한다면, $s_t$는 넘어지기 매우 쉬운 상태인데도 불구하고 아직까지 negative reward를 받지는 않았으므로(넘어지지는 않았으므로) "이 근처 상태들은 괜찮다"고 잘못 학습하게 됩니다. $s_{t+1}$에서 넘어지는 negative 신호가 오더라도, 이미 그 전에 positive 방향으로 여러 번 업데이트가 되어버린 거죠. 

이처럼 temporal correlation이 문제가 되는 근본적인 이유는 i.i.d. 가정의 위반입니다. SGD가 잘 동작하기 위해서는 sample들이 i.i.d.여야 합니다. 그런데 게임을 순서대로 플레이하면서 얻는 연속된 transition들은 서로 매우 유사해요. 예를 들어 t=100과 t=101의 게임 화면은 거의 똑같죠. 이런 샘플들로 학습하면 현재 겪고 있는 상황에만 과적합됩니다. 결국 network가 편향된 방향으로만 업데이트되며 학습이 불안정해지고 발산할 수 있다는 게 핵심입니다.

![](04.png)

또 다른 이슈는 online learning으로는 이전에 겪었던 중요한 experience들을 잊어버려서 나중에 같은 실수를 반복할 수 있다는 점입니다.

이 두 가지 문제를 해결하기 위해서 Experience replay라는 기법이 사용됩니다. Experience replay는 replay buffer라는 메모리에 이전 1000개의 transition(s,a,r,s')을 저장합니다. 그리고 DQN은 replay buffer에서 mini-batch 크기만큼 transition들을 랜덤으로 sample합니다. 

이렇게 하면 temporal correlation을 줄일 수 있고, mini-batch를 사용함으로써 학습 속도를 개선하며, 같은 sample들을 여러 번 학습에 사용하기 때문에 data 측면에서 효율적입니다.

Replay buffer가 DQN에서 동작하는 과정은 다음 그림과 같습니다.

![](05.png)

먼저 $\epsilon$-greedy policy를 이용해 action $a_t=\arg\underset{a}{\max} \; Q(s_t, a; \theta)$를 고릅니다. Q값은 CNN으로부터 도출됩니다. 고른 action을 emulator에서 실행 후, reward $r_{t+1}$과 $s_{t+1}$을 확인합니다. 

두 번째로, 얻은 transition $(s_t,a_t,r_{t+1},s_{t+1})$을 replay buffer에 저장합니다. 만약 mini-batch 크기가 200이라면 replay buffer에서 200개의 transition을 sample 후, 이를 이용해 Q-network를 업데이트합니다.

이때 메모리가 부족하다면 너무 오래된 transition을 폐기합니다.
