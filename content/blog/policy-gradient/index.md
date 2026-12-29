---
title: "[RL] 21강 Policy Gradient Algorithm"
date: 2026-04-08T00:10:31+09:00
categories: ["강화학습"]
tags: []
summary: "DQN은 state을 input으로 받아 Q value를 출력했고, output vector의 크기는 action의 개수만큼이었습니다. 따라서 continuous state space도 input으로 받아 처리할 수 있었지만, action space가 너무 커지면 안 된다는 단점이…"
canonicalURL: "https://velog.io/@sybyrr/RL-21강-Policy-Gradient-Algorithm"
---

![](01.png)
> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다.

## 1. Policy Gradient Algorithm

DQN은 state을 input으로 받아 Q value를 출력했고, output vector의 크기는 action의 개수만큼이었습니다. 따라서 continuous state space도 input으로 받아 처리할 수 있었지만, action space가 너무 커지면 안 된다는 단점이 있었죠.

Policy Gradient algorithm은 continuous action space도 처리할 수 있도록 설계되었습니다. $Q(s,a)$를 학습해서 그 값을 보고 좋은 값을 찾아 간접적으로 policy를 구성하는 DQN과 달리 PG는 value를 거치지 않고 policy 자체를 직접 output으로 가집니다. 즉, output vector의 크기가 action variable의 개수 또는 action의 개수인 겁니다.

![](02.png)


예를 들어 로봇의 관절($v_1,v_2,v_3,v_4$)를 움직이는 task가 있다고 하겠습니다. 이때 action variable은 각 관절을 얼마나 움직일지를 나타낸 $a_1,a_2,a_3,a_4$의 4개이고, 각 관절마다 -90도부터 90도까지 181가지로 움직일 수 있습니다. 4개의 관절에서 181종류의 action을 취할 수 있으므로 action space의 크기는 $181^4$이 됩니다.

만약 DQN으로 이 task를 해결하려고 한다면, input state에 대해 $181^4$개(10억개 정도)의 output을 내뱉어야 합니다. 메모리 한계로 거의 불가능한 정도죠. 하지만 PG를 이용하면 724(4x181)개만 출력하면 됩니다. 현재 state에서 관절을 얼마나 움직일지를 나타내는 확률분포를 각 action variable에 대해서 출력하니까요. 만약 continuous하게 다룬다면 각도에 대한 평균이랑 표준편차만 출력하면 돼서, 8개로 확 줄어듭니다.

이런 차이의 근본 원인은 학습 대상에 있습니다. DQN은 Q값(value)을 학습해서 간접적으로 정책을 만들기 때문에 value-based algorithm이라고 하고, PG는 정책 자체를 직접 학습하기 때문에 policy-based algorithm이라고 합니다.

### Stochastic Policy

PG에서는 stochastic policy를 내뱉습니다. Action space가 연속적이라면 input $s$에 대해 action에 대한 $\mu$와 $\sigma$가 함께 나오고, 이산적이라면 각 action variable들이 가질 수 있는 값들의 확률분포가 나옵니다. 이를 통해 probability distribution이 구성되고, 그 분포에서 action을 sampling합니다. 

![](03.png)

DQN에서는 Q값이 가장 높은 행동을 선택해 $\epsilon$-greedy policy를 취함으로써 확률적인 특성을 가졌는데, PG에서는 output부터 probabilistic하므로 굳이 $\epsilon$-greedy policy를 따로 구현할 필요가 없습니다. 또 확률분포의 파라미터를 출력하는 형태라서 미분이 가능하게 되고, gradient를 계산하기도 쉽죠.

### Updating Network

Forward pass에서 action에 대한 확률분포를 출력했다면, backward pass에서는 total reward($r(\tau)$)를 최대화하는 쪽으로 parameter $\theta$를 업데이트합니다.

$\tau$는 trajectory라고 하는데, agent가 환경과 상호작용하면서 만들어낸 하나의 episode의 전체 기록입니다. 따라서 total reward $r(\tau)$는 시점 0부터 T까지, 즉 episode가 시작할 때부터 끝날 때까지 emulator가 반환한 reward의 총합으로 계산됩니다.

$$
\text{Trajectory} \; \tau = s_0,a_0,r_1,s_1,a_1,...,s_T
$$

$$
\text{Total reward}\;r(\tau)= r_1+r_2+r_3+...+r_T
$$

실제로는 같은 policy를 가지더라도 만들어지는 trajectory가 여러 개이기 때문에, 목적함수는 total reward의 기댓값입니다.

$$
\text{Objective Function}\;J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[ r(\tau) \right] = \int \pi_\theta(\tau) \, r(\tau) \, d\tau
$$

참고로 action space와 state space가 이산적이라면 $\sum$으로 계산될 겁니다.

그리고 optimal parameter을 찾기 위해, gradient 'ascent'를 사용합니다. 기본적으로 어떤 함수를 최대화시키는 것이 목적이기 때문에 통상적인 gradient descent를 사용하지 않습니다.

$$
\theta \leftarrow \theta + \eta \nabla_\theta J(\theta)
$$

전체 구조를 생각해보면, 어떤 state가 주어졌을 때 PG network가 action distribution을 반환하고, 거기서 sample된 action을 emulator에서 실행 후, reward와 next state를 받습니다. 그리고 next state가 다시 PG network로 들어갑니다.

이 과정을 episode가 끝날 때까지 반복하면서 trajectory를 얻습니다. 이따가 설명하겠지만, 매 step마다 쌓인 network의 input, output (s,a) pair을 통해 gradient가 누적되고, action의 probability distribution을 최적화하는 쪽으로 파라미터가 업데이트됩니다.

### Total reward and V-value

목적함수가 $$\mathbb{E}_{\tau \sim \pi_\theta}\left[ r(\tau) \right]$$인 데에는 이유가 있습니다. 결국 우리는 각 state에서의 v-value를 최대화하는 policy를 찾고 싶습니다.

### No Experience Replay?

DQN에서 experience replay를 쓰는 이유는 두 가지입니다. 먼저 DQN은 어떤 policy를 평가하는 것이 아니고, 그저 '어떤 state에서 어떤 action을 하면 어떤 reward를 받더라'를 학습하는 off-policy 방식이기 때문에 어떤 시점의 policy에서 만든 transition이 들어오든 상관이 없습니다. 그래서 과거의 transition들을 저장해두고 마음껏 사용할 수 있습니다.

![](04.png)

또, online DQN의 경우 특정 trajectory에서 발생한 transition들이 연속해서 들어오므로, 사건들이 서로 연관되어 있는 temporal correlation이 생깁니다. 

반면에 PG는 $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[ r(\tau) \right]$에서 볼 수 있듯이 목적함수 자체가 특정 policy 내에서의 trajectory에 대해 정의되어 있는 on-policy 방식입니다. 따라서 기댓값의 불편추정량을 만들려면 같은 policy 내부에서 trajectory를 sampling해야 합니다.

나아가 PG는 현재 trajectory 전체를 보낸 후 state를 다시 initialize하고 새로운 trajectory를 생성합니다. 그리고 생성된 여러 trajectory들이 mini-batch 내부에 들어갑니다. 따라서 각 trajectory들은 독립적인 episode입니다. 

PG는 temporal correlation이 생길 이유도 없고, replay buffer에 trajectory를 저장해둔다고 해서 나중에 쓸 기회도 없으니 replay buffer을 사용하지 않습니다. 참고로 online DQN처럼 사용한 trajectory를 버려야 한다는 점이 PG의 bottleneck이라고 하네요. (sample inefficiency)

### Dealing with Gradients

이제 남은 부분은 $\nabla_\theta J(\theta)$를 어떻게 계산하는지입니다. 이건 'Policy Gradient Theorem'을 통해 구할 수 있습니다. 

![](05.png)

결국 기댓값 내부는 total reward와 각 action들에서의 gradient를 곱한 값이 됩니다. 직관적으로, $\nabla_\theta \log \pi_\theta(a_t | s_t)$는 해당 $a_t$, $s_t$가 선택될 확률을 높이는 방향을 가리키는 vector입니다. 

여기에 $r(\tau)$가 곱해지는데, 만약 trajectory 전체의 보상이 양수이면 전체 episode가 진행되는 동안 쌓인 gradient도 양수가 됩니다. 따라서 그 episode에서 했던 모든 action에 대해 선택될 확률이 올라갑니다. 반대로 음수이면 그 action들을 덜 선택하도록 업데이트됩니다.

아까 말했듯이 이 expectation은 policy $\pi_\theta$에 따라 sampling된 mini-batch의 trajectory들을 사용함으로써 근사할 수 있습니다. 이는 $\pi_\theta$의 확률 분포에 따라 가중 평균한 값이므로 불편추정량이 됩니다.

### Replacing Total Reward

원래는 trajectory 전체의 reward가 모든 time step의 gradient에 곱해졌습니다. 그런데 이것은 두 가지 문제가 있습니다.

- High Variance

$r(\tau)$는 trajectory마다 크게 들쭉날쭉합니다. Gradient에 이런 들쭉날쭉한 값이 곱해지면 학습이 불안정해집니다.

- Rewards before t

$$
\nabla_\theta J(\theta) = \mathbb{E}\left[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t|s_t) \cdot r(\tau) \right]
$$

원래 식을 다시 보면, 모든 시점의 gradient에게 $r(\tau)$를 곱해줍니다. 

$$
\nabla_\theta \log \pi_\theta(a_t|s_t) \cdot r(\tau)
$$

다시 말하면 시점 t에서 선택한 action $a_t$의 확률을 $r(\tau)$에 비례해서 조정해야 합니다. 하지만 action $a_t$는 시점 t 이후의 보상에만 영향을 줄 수 있습니다. t 이전에 받은 보상들은 $a_t$와 무관하니까 noise가 되죠. Variance를 크게 만듭니다.

$$
\nabla_\theta \log \pi_\theta(a_t|s_t) \cdot \Big( \underbrace{r_1 + r_2 + \cdots + r_t}_{a_t \text{ 이전의 보상}} + \underbrace{r_{t+1} + \cdots + r_T}_{a_t \text{ 이후의 보상}} \Big)
$$

이 두 문제를 해결하기 위해 $r(\tau)$ 대신 $G_t$를 씁니다. $G_t$는 discounted return입니다. 

$$
G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \cdots + \gamma^{T-t-1} r_T
$$

$G_t$를 쓰면 같은 trajectory 내에서도 action들의 평가가 갈리므로, 좋은 action과 나쁜 action을 구분해서 update할 수 있습니다.

---

### Conclusion

Policy Gradient Algorithm을 한 문장으로 나타내면 'initialize된 policy를 최적화하는 알고리즘'입니다. 

좀 더 자세히 말하자면, 먼저 parameter을 초기화한 후 환경과 상호작용하여 trajectory를 수집합니다. 그리고 각 trajectory의 return을 계산해서 어떤 action이 좋았는지 평가합니다. 이를 통해 좋은 action들의 probability는 올리고, 나쁜 action들의 probability는 낮추는 방향으로 파라미터를 업데이트합니다. 이제 update된 policy로 다시 trajectory를 수집합니다.

여기까지 배운 내용을 구현한 것이 다음 시간에 다룰 REINFORCE입니다.
