---
title: "18강 DQN (2)"
date: 2026-03-27T16:02:21+09:00
categories: ["강화학습"]
tags: []
summary: "17강에서 Experience Replay까지 살펴보았습니다. Naive DQN의 loss를 다시 보겠습니다. 따라서 loss function은 다음과 같이 바뀝니다. 전체 알고리즘은 위 그림과 같습니다. 1000개의 step마다 Target network의 parameter 값을…"
canonicalURL: "https://velog.io/@sybyrr/18강-DQN-2"
---

> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다.

17강에서 Experience Replay까지 살펴보았습니다.

## 1. Target Network

Naive DQN의 loss를 다시 보겠습니다.

$$
L(\theta) = \left[ r_{t+1} + \gamma \max_{a} Q(s_{t+1}, a; \theta) - Q(s_t, a_t; \theta) \right]^2
$$

여기서 target값의 Q-value와 예측값의 Q-value 모두 같은 parameter $\theta$를 사용합니다. 이러면 $\theta$가 업데이트됨에 따라 예측값과 target값이 함께 움직여서, 수렴하기 매우 힘듭니다. 이것이 non-stationary target problem입니다.

그래서 DQN은 네트워크를 2개로 분리합니다. 
- Behavior Network : 실제로 action을 선택하고, gradient descent로 $\theta$를 업데이트하는 network
- Target Network : Target 값을 계산하는 데에 쓰는 네트워크. Behavior Network의 특정 시점의 parameter 값을 복사하고, 학습하지 않음.

따라서 loss function은 다음과 같이 바뀝니다.

$$
L(\theta) = \frac{1}{B} \sum_{i} \left[ r_{i+1} + \gamma \max_{a} \hat{Q}(s_{i+1}, a; \hat{\theta}) - Q(s_i, a_i; \theta) \right]^2
$$

Behavior Network는 고정된 $\hat{\theta}$를 보고 업데이트하므로 안정적으로 학습할 수 있습니다.
물론 target 값은 학습이 끝날 때까지 고정되는 것이 아니고, 매 1000개의 step마다 한 번씩 behavior network의 parameter와 동기화됩니다.

![](01.png)

전체 알고리즘은 위 그림과 같습니다.

1. forward : State를 input으로 받아 behavior Network의 forward pass를 거쳐 action별로 Q-value를 구한 후, $\epsilon$-greedy policy로 action을 결정합니다. 선택된 action을 emulator에서 실행하고, 다음 state와 reward를 받습니다. 이렇게 [s,a,r,s']의 transition이 생겼다면 replay buffer에 저장해둡니다. 
2. loss 계산 : Replay buffer에서 B개의 transition들을 sample해 각각에 대해 target network를 지나 $y_i=r_{i+1}+\gamma max_a \hat{Q}(\phi_{i+1},a;\hat\theta)$를 계산합니다. 계산한 target 값과 예측값의 차이를 계산합니다.
3. backward : Gradient Descent를 수행해 behavior network의 parameter $\theta$값을 업데이트합니다.

1000개의 step마다 Target network의 parameter 값을 업데이트해주고, 만약 replay buffer의 메모리가 모두 찼다면 가장 오래된 transition을 지웁니다.


![](02.png)

이렇게 Replay Buffer, Target network를 사용한 DQN의 성능은 이전 모델들은 물론 ablation model과 비교해도 확연하게 앞섭니다. 

## 2. CNN in DQN

DQN은 4 frame의 84x84 이미지를 input으로 받습니다. 흑백 이미지를 받는다고 해도, 가능한 모든 state의 개수는 $2^{84*84*4}$개입니다. 따라서 Neural Network를 사용하고, 그 중에서도 이미지를 처리하기에 용이한 CNN 구조를 사용합니다. 

CNN은 Convolution layer와 Pooling layer가 핵심인데, 여기서는 pooling layer을 사용하지 않습니다. Pooling layer을 사용하는 주 목적은 translation invariance인데, atari game에서는 물체가 어디 있는지가 매우 중요하기 때문입니다.
