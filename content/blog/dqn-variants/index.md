---
title: "[RL] 19강 DQN variants"
date: 2026-04-01T21:56:12+09:00
categories: ["강화학습"]
tags: []
summary: "Multi-step learning은 일반적인 Q-learning과 달리 여러 step 이후의 reward를 계산해 공식에 집어넣습니다. 이때 적당한 n을 선택한다면 학습 속도가 매우 빨라진다고 합니다. 문제는 Q network에는 언제나 noise가 존재한다는 겁니다. noise로…"
canonicalURL: "https://velog.io/@sybyrr/RL-19강-DQN-variants"
---

> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다.

## 1. Multi-step Learning

Multi-step learning은 일반적인 Q-learning과 달리 여러 step 이후의 reward를 계산해 공식에 집어넣습니다.

$$
r_{t+1}^{(n)} = \sum_{k=0}^{n-1} \gamma^k r_{t+k+1}
$$

$$
L(\theta) = \left[ r_{t+1}^{(n)} + \gamma^n \max_a \hat{Q}(s_{t+n}, a; \hat{\theta}) - Q(s_t, a_t; \theta) \right]^2
$$

Target Q-value를 계산할 때에 중요한 값은 emulator에서 직접적으로 주어진 reward $r$입니다. 따라서 추정치에 대한 의존도를 줄이고, 실제 보상의 비중을 최대화하기 위해 emulator에서 여러 step을 실행하는 거죠. 이때 쓰는 reward의 식을 truncated n-step return이라고 합니다. Truncated가 붙는 이유는 전체 step이 아닌 n개의 step에서 주어지는 reward만 계산하기 때문입니다.

이때 적당한 n을 선택한다면 학습 속도가 매우 빨라진다고 합니다.

## 2. Double DQN

이번에는 target Q-value에서 $\max_a \hat{Q}(s_{t+n}, a; \hat{\theta})$ 부분을 건드립니다. 현재 식은 target network가 Q값이 가장 높은 행동을 고르고, 그 Q값을 그대로 target으로 사용합니다. 

$$
L(\theta) = \left[ r_{t+1} + \gamma \max_a \hat{Q}(s_{t+1}, a; \hat{\theta}) - Q(s_t, a_t; \theta) \right]^2
$$

문제는 Q network에는 언제나 noise가 존재한다는 겁니다. noise로 인해 어떤 Q값은 실제보다 높게, 어떤 Q값은 실제보다 낮게 추정될 수 있습니다. 그런데 max operation을 취하면 우연히 높게 측정된 action이 선택될 확률이 높아지고, 실제보다 과대평가된 action을 계속 선택하면 결국 학습이 무너집니다. 

물론 Q값 자체가 중요한 것은 아니고, 어떤 action이 선택되느냐가 더 중요하기 때문에 모든 Q값이 동일하게 과대평가되면 문제가 생기지 않습니다. 하지만 우리는 sample을 통해 학습하므로, sample에 많이 등장하는 state, action pair에 대해서는 많은 오차가 누적될 수밖에 없습니다. 따라서 실제로는 Q값의 오차가 들쭉날쭉합니다.

Double DQN은 action을 선택하는 network와 평가하는 network를 독립적으로 사용함으로써 이 문제를 해결합니다.

$$
L(\theta) = \left[ r_{t+1} + \gamma \hat{Q}\!\left(s_{t+1}, \argmax_a Q(s_{t+1}, a; \theta); \hat{\theta}\right) - Q(s_t, a_t; \theta) \right]^2
$$

Target Q값의 식을 자세히 보면, action을 선택하는 network는 behavior network이고, 그 action을 평가하는 network는 target network입니다.

이렇게 하면 behavior network가 noise 때문에 우연히 높게 추정한 행동을 골라도, target network가 독립적으로 평가하기 때문에 그 행동의 Q값이 반드시 높게 나오지는 않습니다. 두 네트워크의 noise가 서로 다르므로 overestimation이 상쇄되는 효과가 생깁니다.

그리고 DQN에 이미 존재하는 두 network를 그대로 활용하기 때문에 추가적인 네트워크 없이 구현할 수 있다는 것이 큰 장점입니다.

## 3. Prioritized Replay

일반적인 DQN에서는 transition들을 mini-batch 크기만큼 uniformly sample합니다. 하지만 로봇이 걷는 task를 예로 들자면, 대부분은 의미 없이 넘어지기만 하고 제대로 된 reward를 받는 transition은 많지 않습니다. 학습이 더 빠르게 진행되려면, 중요한 transition을 더 자주 경험해봐야 합니다. 

중요한 transition을 결정하려면, 그 transition으로부터 얼마나 학습할 수 있는지를 측정해야 합니다. Gradient descent 알고리즘을 잘 생각해보면 현재 agent의 예측값과 target 값의 격차가 클수록, 즉 loss가 클수록 더 많은 update가 이루어집니다. 

따라서 다음과 같은 식으로 transition이 뽑힐 likelihood를 대체합니다. 

$$
p_i = \left| r_{i+1} + \gamma \max_a \hat{Q}(s_{i+1}, a; \hat{\theta}) - Q(s_i, a_i; \theta) \right| + \epsilon
$$

직관적으로 생각했을 때, 학습 초기에는 매번 로봇이 넘어집니다. 그래서 Q-network는 거의 모든 상태에서 "어차피 곧 넘어질 것"이라고 학습하게 되고, Q값을 전반적으로 낮게 추정하게 됩니다. 

만약 로봇이 또 넘어졌다면, Q-net 입장에서 예상 가능한 일이 일어났을 테니, error값이 매우 작습니다. 하지만 어쩌다 로봇이 걷기에 성공했다면 큰 reward를 받습니다. 그래서 실제 reward와 예측값의 격차가 매우 커집니다.

TD error가 크다는 것은 에이전트가 예상하지 못한 일이 벌어졌다는 뜻입니다. 학습 초기에는 그런 경험이 희귀하므로 에이전트가 성공을 예측하지 못하고, 그래서 성공 transition의 TD error가 큽니다. Prioritized replay는 이렇게 surprising한 경험을 더 자주 샘플링해서 에이전트가 빠르게 성공 패턴을 학습하도록 돕는 것입니다. 우리는 이미 TD error를 학습 당시에 계산했으므로, 연산량도 별로 늘지 않죠.

$\epsilon$은 확률값이 0이 되지 않도록 하기 위한 장치입니다.

Prioritized Replay는 두 가지 문제점이 있습니다.

- Lack of diversity : stochastic sampling prioritization으로 해결
- Introduces bias : Importance sampling weights로 해결

이 두 가지 문제점을 해결하는 장치를 차례대로 알아보겠습니다.

### Stochastic Sampling Prioritization

한 번 sampling할 때마다 Q-net의 파라미터가 바뀌므로, 원칙적으로 $p_i$값은 매 step 다르게 계산되어야 합니다. 하지만 replay buffer에 존재하는 모든 transition들의 $p_i$값을 업데이트하는 것은 시간이 너무 오래 걸립니다. 그래서 실제로는 sampling된 mini-batch 내부의 transition들에 대해서만 $p_i$값을 업데이트합니다. 

이렇게 하면 한 번도 다시 뽑히지 않은 transition의 priority는 오래된 $\theta$로 계산된 값 그대로 남아 있게 됩니다. 초기에 우연히 TD error가 높았던 transition은 priority가 높은 채로 유지되어 계속 뽑히고, 초기에 낮았던 transition은 낮은 채로 방치되어 거의 안 뽑힙니다. 파라미터가 계속 바뀌면서 그 transition들의 진짜 TD error도 달라졌을 수 있는데도요. 이게 lack of diversity와 overfitting으로 이어집니다.

따라서 likelihood를 실제 확률값으로 정규화할 때 약간의 트릭을 사용합니다.

$$
P(i) = \frac{p_i^{\alpha}}{\sum_k p_k^{\alpha}}
$$

$\alpha$값은 얼마나 priority를 반영할지 결정합니다. 만약 $\alpha$가 0이라면 모든 확률값이 $1/N$이 되어 uniform random sampling이 됩니다. 즉 priority를 전혀 적용하지 않는 거죠. $\alpha$가 1이라면, priority를 100% 사용하는 것입니다. 

$\alpha$가 0부터 1 사이라면, prioritization과 uniform random sampling을 적절히 interpolate할 수 있습니다. 우선순위 자체는 유지하되, 확률값 사이의 격차를 줄입니다.

### Importance Sampling Weights

기본 DQN은 mini-batch gradient descent를 사용해서 batch gradient descent를 근사합니다. 

$$
\mathbb{E}\left[ \nabla_\theta L(\theta) \right] = \frac{1}{M} \sum_{i=1}^{M} \nabla_\theta L_i(\theta)
$$

이 추정치가 불편추정량이 되기 위해서는 transition들이 uniform하게 sample되어 골고루 반영돼야 합니다. 그런데 prioritized replay는 TD error가 큰 transition들이 너무 많이 뽑히기 때문에, gradient가 소수의 transition들의 loss를 줄이는 방향으로 업데이트됩니다. 즉, 편향이 생깁니다. 

그래서 gradient를 업데이트할 때 가중치를 곱하여 자주 뽑힌 transition들의 gradient 기여를 줄입니다. 이때 N은 replay buffer의 크기입니다.

$$
w_i = \left( \frac{1}{N} \cdot \frac{1}{P(i)} \right)^{\beta}
$$

학습할 때는 $\max_k w_k$로 나누어 줌으로써 안정성을 유지합니다.

$\beta$가 1이라면 확률을 $1/N$로 만들어주는 꼴이니까, priority의 영향을 완전히 지우고 왜곡도 최소화하는 것입니다. 만약 0이라면 priority를 완전히 유지하지만 왜곡이 커지는 거죠.

처음 학습을 시작할 때는 왜곡이 좀 있더라도 빠르게 학습하는 편이 더 유리합니다. 반면에 학습이 끝날 때쯤에는 최대한 편향을 줄이는 쪽이 더 좋습니다. 따라서 $\beta$값을 작은 값에서 시작했다가, 학습이 진행될수록 더 크게 만드는 방식을 주로 선택합니다.

학습 당시에 어떻게 이용되는지 살펴보겠습니다.

$$
L(\theta) = \left[ r_{i+1} + \gamma \hat{Q}(s_{i+1}, a^*; \hat{\theta}) - Q(s_i, a_i; \theta) \right]^2
$$

이걸 $\theta$에 대해 미분하면

$$
\nabla_\theta L(\theta) = 2 \left[ r_{i+1} + \gamma \hat{Q}(s_{i+1}, a^*; \hat{\theta}) - Q(s_i, a_i; \theta) \right] \cdot \left( -\nabla_\theta Q(s_i, a_i; \theta) \right)
$$

여기서  $\delta_i = \text{target} - Q(s_i, a_i; \theta)$으로 두고, 상수를 무시하고 $w_i$를 곱해주면

$$
\Delta \leftarrow \Delta + w_i \cdot \delta_i \cdot \nabla_\theta Q(s_i, a_i; \theta)
$$

위와 같은 형태가 됩니다.

이제 double DQN과 prioritized replay를 모두 적용한 전체 알고리즘을 보겠습니다.

![](01.png)

Double DQN과 prioritized replay, stochastic sampling, importance sampling은 가장 안쪽 반복문 내부에서만 구현되었습니다. 나머지는 평범한 DQN과 같습니다.

이때 새로 생성된 transition은 가장 높은 priority를 부여하는데요, 매우 중요한 transition일 수도 있으니 일단 먼저 뽑힐 수 있는 기회를 주고, 그 다음에 중요도에 따라 조정되는 구조입니다.
