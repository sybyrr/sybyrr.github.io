---
title: "Imitation Learning (3)"
date: 2026-06-13T23:26:02+09:00
categories: ["강화학습"]
tags: []
summary: "지금까지 다뤘던 Behavior Cloning과 DAgger는 모두 expert의 label을 단순히 베끼는 방식으로 학습했습니다. 그래서 expert의 행동을 단순히 따라할 뿐 '왜' 그 행동을 하는지는 모릅니다. 오늘은 expert의 state, action…"
canonicalURL: "https://velog.io/@sybyrr/Imitation-Learning-3"
---

> Imitation learning (3) : Inverse RL 

지금까지 다뤘던 Behavior Cloning과 DAgger는 모두 expert의 label을 단순히 베끼는 방식으로 학습했습니다. 그래서 expert의 행동을 단순히 따라할 뿐 '왜' 그 행동을 하는지는 모릅니다. 오늘은 expert의 state, action demonstration만 보고 expert가 실제로 추구한 바를 학습하려는 방법을 배웁니다.

## 1. Inverse RL : Motivation

우리가 지금까지 배웠던 'forward' RL (DQN, PG, PPO..) 은 모두 reward function이 주어진 상태에서 agent가 환경과 상호작용하며 policy를 최적화합니다. 

하지만 현재 우리 setup에서는 expert의 demonstration만 주어졌을 뿐, reward는 전혀 주어지지 않았으므로, 반대로 expert의 data로부터 reward를 복원하고자 합니다. 이것이 Inverse RL의 최종 목표입니다.

- Forward RL : Given dynamics(simulator) $P(s'|s,a)$, reward $R(s,a)$, find optimal policy $\pi^*$
- Inverse RL : Given dynamics $P(s'|s,a)$, expert demonstrations from $\pi^*$, find reward $R(s,a)$ that makes $\pi^*$ optimal

Reward function을 굳이 찾으려는 이유는, reward 함수가 transferable하기 때문입니다. Expert가 달성하려는 목표를 가장 명시적으로 드러내는 함수이기도 하고, 같은 조건에서만 재사용할 수 있는 policy와 달리 dynamics나 initial state 등이 바뀌어도 동일하게 적용 가능합니다. 

Expert가 좇으려던 reward function만 찾을 수 있다면, forward RL로 새로운 agent를 학습시키고, 나아가 더 많은 환경에서 같은 함수를 써먹을 수 있습니다. 

Inverse RL에는 근본적인 어려움이 있는데, 바로 같은 demonstration을 설명할 수 있는 reward function이 수도 없이 많다는 점입니다 (1-to-N 문제). 이걸 ill-posed problem이라고 합니다. 예를 들어, 만약 reward function $R$이 expert의 행동을 설명할 수 있다면, 그것의 선형 조합인 $cR+d$ 또한 expert를 설명 가능합니다. 

따라서 앞으로 등장할 방법론들은 모두 이 ambiguity를 해소하기 위한 inductive bias를 제시합니다.

## 2. Inverse RL : Apprenticeship Learning 


#### Linear Reward 

여기서 제시한 inductive bias는 reward를 feature들의 linear combination으로 정의하는 겁니다. 

$$
R(s) = w^T \varphi(s)
$$

여기서 $\varphi(s)$가 우리가 직접 만든 고정된 feature vector이고, $w$는 학습 대상인 weight vector입니다. 예를 들어 feature는 distance to lane center, speed deviation, distance to nearest obstacle 등의 변수마다 하나의 값을 지정한 vector로 표현 가능합니다.

말하자면 linear regression 문제로 단순화한 겁니다. 임의의 reward를 학습하는 무한 차원 문제를, $w$라는 유한 차원 weight vector를 학습하는 문제로 축소시킨 거죠. 물론 feature들의 linear combination으로 나타낼 수 있는 reward만 다루게 된다는 제약이 생기지만, feature 자체를 expressive하게 만들면 됩니다.

#### Feature Expectations

이제 문제를 linear regression처럼 정의했지만, 정작 따라갈 GT가 주어져 있지 않아서 아직 $w$를 학습할 수 없습니다. 우리의 처음 setup은 'reward가 주어져 있지 않다'였으니까요. 따라서 위 가정을 기반으로 다음과 같은 과정을 거칩니다.

먼저 feature expectation을 정의합니다. 

$$
\mu(\pi) = \mathbb{E}_{\tau \sim \pi}\left[ \sum_t \gamma^t \varphi(s_t) \right]
$$

Policy의 행동을 feature 관점에서 요약한 vector로 보면 됩니다. 이미 우리가 feature를 직접 정의함으로써 계산 가능한 값입니다. 이제 Reward function $R(s) = w^T \varphi(s)$을 feature vector 자리에 대입해봅시다. $R$을 대입하면 좌변의 기대 보상 합, 즉 value function $V^\pi$를 $\mu$로 표현할 수 있습니다.

$$
\begin{aligned}
V^\pi 
&= \mathbb{E}_{\tau \sim \pi}\left[ \sum_t \gamma^t R(s_t) \right] \\
&= \mathbb{E}_{\tau \sim \pi}\left[ \sum_t \gamma^t\, w^T \varphi(s_t) \right] 
&& \text{(선형 보상 } R(s) = w^T \varphi(s) \text{ 대입)} \\
&= w^T\, \mathbb{E}_{\tau \sim \pi}\left[ \sum_t \gamma^t \varphi(s_t) \right] 
&& \text{($w$는 상수라 기대값 밖으로)} \\
&= w^T \mu(\pi) 
&& \text{($\mu(\pi)$의 정의 사용)}
\end{aligned}
$$

이제 결정적인 결론을 도출할 수 있습니다. $w$가 고정되어 있다는 전제 하에, policy의 feature expectation $\mu$만 expert와 맞추면 $w$가 무엇이든 그 policy는 expert와 평균적인 성능이 같습니다. 

> If $\mu(\pi) = \mu(\pi^*)$, then $V^\pi = V^{\pi^*}$ for every choice of $w$.

수학적으로는, $V^\pi=w^T \mu(\pi)$에서, $V^\pi-V^{\pi^*}=w^T (\mu(\pi)-\mu(\pi^*))$이므로 $\mu(\pi)=\mu(\pi^*)$일 경우 성능 차이는 없습니다. 모호한 $w$를 결정하지 않아도, policy 간 feature expectation만 맞추면 성능이 보장되는 거죠. 따라서 우리 목표는 $w$ 맞추기에서 $\mu$ 맞추기로 옮겨갑니다.

주의할 점은, 여전히 reward 자체의 ambiguity가 해결되지 않았으므로 reward 자체가 결정되지는 않습니다. 이게 바로 다음 방법론의 motivation이 됩니다.

#### Apprenticeship Learning (Abbeel and Ng, 2004)

그렇다면 이제 본격적으로 $\mu(\pi)$를 어떻게 $\mu(\pi^*)$에 맞출지, 그 알고리즘을 살펴보겠습니다. 아이디어는 단순한데, $\mu(\pi)=\mu(\pi^*)$인 $\pi$를 직접 만드는 것이 어려우니까, 반복적으로 좁혀 나가는 방식입니다.

먼저 목표로 하는 $\mu(\pi^*)$를 정의해야 하는데, expert가 만드는 모든 trajectory에 대한 기댓값을 직접 구할 수 없으니, 우리의 data로 근사한 값을 사용합니다.

$$
\hat{\mu}_E = \frac{1}{m} \sum_{i=1}^{m} \sum_t \gamma^t \varphi\!\left(s_t^{(i)}\right)
$$

위 값은 우리의 data와 직접 정의한 feature vector로 얻을 수 있는 값입니다. 이걸 기준으로 알고리즘이 동작합니다.


**Input:** expert demonstrations $\{\tau_1, \dots, \tau_m\}$, features $\varphi$, dynamics $P(s'\mid s,a)$

1. Estimate expert feature expectation:

$$
\hat{\mu}_E = \frac{1}{m} \sum_{i=1}^{m} \sum_t \gamma^t \varphi\!\left(s_t^{(i)}\right)
$$

2. Initialize a random policy $\pi_0$ and compute $\mu(\pi_0)$.

3. For $i = 1, 2, \dots$ :

a. Find the weight vector $w_i$ maximizing the margin:

$$
\max_{w,\, t} \; t 
\quad \text{s.t.} \quad 
w^T \hat{\mu}_E \geq w^T \mu(\pi_j) + t \;\; \forall j \in \{0, \dots, i-1\}, 
\quad \lVert w \rVert_2 \leq 1
$$

b. Solve forward RL with reward $w_i^T \varphi(s)$ to obtain $\pi_i$.

c. Compute $\mu(\pi_i)$. Stop when $t \leq \epsilon$.

4. Return the mixture of policies whose feature expectation is closest to $\hat{\mu}_E$.


3번이 핵심이므로 자세히 풀어보겠습니다. 한마디로 지금까지 찾은 policy들과 expert policy를 가장 잘 구별하는 $w$를 찾는 것입니다. 먼저 떠올릴 것은 앞서 본 $V^\pi=w^T \mu(\pi)$입니다. 

다시 말해 $w$로 feature expectation을 내적하면 policy의 점수(성능)가 나오는데, 여기서 $w$는 채점 기준의 역할을 합니다. 그러니 $w^T \hat{\mu}_E$는 '채점 기준 $w$로 채점했을 때 expert의 점수'를 나타내고, $w^T \mu(\pi_j)$는 '같은 기준으로 채점했을 때 기존 정책 $\pi_j$의 점수'를 나타냅니다.

$w^T \hat{\mu}_E \geq w^T \mu(\pi_j) + t$ 의 의미는 '기준 $w$로 채점하면, expert가 지금까지 모든 정책 $\pi_j$를 적어도 $t$만큼의 차이로 이긴다'는 조건입니다. 여기서 $t$는 그 점수 차이(margin), 즉 "expert가 기존 정책들을 얼마나 확실히 앞서는가"입니다.

$\max_{w,t} t$는 그 차이를 가장 크게 만드는 $w$를 선택한다는 의미입니다. 즉 "expert와 기존 정책들의 점수 격차가 가장 크게 벌어지도록 하는 채점 기준"을 찾는 것이 목표입니다. 직관적으로, expert는 잘했다고 보고 기존 정책들은 못했다고 보는, 그 대비가 가장 선명한 $w$입니다.

왜 이걸 찾냐면, 그게 곧 "기존 정책들이 expert에 비해 어느 방향에서 부족한가"를 가리키는 방향이기 때문입니다. expert가 크게 앞서는 기준이 있다는 건, 그 기준이 평가하는 feature에서 기존 정책들이 expert를 못 따라가고 있다는 뜻입니다. 그 방향을 알면, 다음 단계에서 바로 그 방향을 reward로 삼아 "그 부족한 부분을 메우는 새 정책"을 만들 수 있습니다. 

기하적으로 보면, 기존 policy의 $\mu(\pi_j)$를 점으로 찍고 convex hull을 만들었을 때 expert 점 $\hat{\mu}_E$와 그 hull을 가장 넓은 간격으로 갈라놓는 hyperplane을 찾는 겁니다. 그 hyperplane의 법선 벡터가 바로 $w$이고, $t$는 그 간격(margin)입니다. 이제 그 간격을 메워주는 $\pi$를 찾아 hull에 추가하면, 점점 expert의 점을 hull이 포위합니다.

norm을 제한하는 것은 $w$가 무한정 커져서 점수 차이가 너무 커지는 문제를 방지하기 위함입니다. $w$의 크기가 아니라 $w$의 방향만을 보려는 시도입니다.

마지막에는 그렇게 모은 policy들의 mixture로 가장 feature expectation이 expert와 비슷한 policy를 반환합니다. 매 episode마다 policy 하나를 골라서 쓰는 방식입니다.


#### Limitations

Apprenticeship Learning은 잘 정의된 문제이고 수렴한다는 수학적 보장이 존재하지만, 두 가지 문제점이 있습니다.

첫 번째는 아까 말했던 것처럼 reward의 ambiguity가 여전히 풀리지 않았다는 점입니다. 여기서는 reward 자체보다는 평균적인 성능이 expert와 비슷한 policy를 찾는 것에 집중하기 때문에, $w$가 결정되지 않더라도 solution을 구할 수 있지만, IRL의 근본적인 목표인 reward recovery를 해결할 수는 없습니다. 

두 번째는 probabilistic semantics가 없다는 점입니다. Expert가 완전히 optimal하다고 가정하고 최적의 해를 찾고자 하는데, 만약 demonstration이 noisy하거나 suboptimal하면 알고리즘의 전제가 흔들립니다.

## 3. Inverse RL : Maximum Entropy

Maximum Entropy IRL은 2008년 AAAI에서 발표된 방법입니다. Apprenticeship Learning의 두 가지 한계점을 maximum entropy라는 하나의 방법으로 동시에 해결합니다.

#### Motivation

MaxEnt는 평균 성능이 비슷한 policy 하나를 찾아내는 것에 그치지 않고, 각 trajectory가 일어날 probability를 부여하는 distribution $P(\tau)$를 도입해서 $w$를 직접 정의하려 합니다. 

이 분포를 정의할 때는 feature expectation을 expert에 맞추되(성능 보장), 그걸 만족하는 여러 분포 중 가장 entropy가 높은 distribution을 선택합니다. Maximum entropy를 사용하는 이유는 data에 fit하는 분포 중 가장 추가적인 assumption이 적기 때문입니다. 

하나의 값으로 고정된 feature expectation이 아니라 분포를 사용함으로써 비로소 entropy 개념을 도입할 수 있고, maximum entropy라는 제약을 부여함으로써 그걸 만족하는 분포가 단 하나로 정의됩니다. Policy도 근본적으로는 분포인데 굳이 $P(\tau)$를 정의하는 이유는, 그래야 목적함수를 풀었을 때 깔끔하게 $w$에 대해 parametrize되기 때문입니다.

#### MaxEnt IRL - Constrained Optimization

다시 말하지만, 우리의 목적은 feature expectation이 expert와 동일하면서, entropy를 maximize시키는 probability distribution $P(\tau)$를 찾는 것입니다.

따라서 다음과 같이 식을 쓸 수 있습니다.

$$
\max_{P}\ H(P) = -\sum_{\tau} P(\tau) \log P(\tau)
\\\quad \text{s.t.} \quad
\sum_{\tau} P(\tau)\varphi(\tau) = \hat{\mu}_E, \quad
\sum_{\tau} P(\tau) = 1
$$

제약은 'feature expectation이 expert와 같아야 한다'이고, 목적함수는 '그 제약을 만족하는 분포 중 엔트로피가 최대인 것을 고른다'입니다. 마지막에는 probability distribution임을 보장하는 제약도 추가합니다.

이때 $H(P)$는 concave(오목)하고, constraint도 convex하므로 위 식을 만족시키는 distribution은 단 하나로 정의됩니다. 따라서 라그랑주 함수로 바꾸어 풀어주면 다음과 같은 결과가 나옵니다. 

$$
P(\tau; w) = \frac{1}{Z(w)} \exp\!\left(w^T \varphi(\tau)\right) \\
\text{where} \;\; Z(w) = \sum_{\tau} \exp\!\left(w^T \varphi(\tau)\right)
$$

위 분포는 Boltzmann distribution인데, $w$로 parameterize되어 있습니다. 식의 의미를 살펴보면, reward가 높은 부분은 큰 probability를, reward가 적은 부분은 작은 probability를 부여합니다. 그 결과 expert가 많이 보여줘서 제약이 강하게 걸리는 부분은 분포가 뾰족해지고, 제약이 느슨한 영역은 고르게 퍼집니다.

Boltzmann distribution에서는 suboptimal한 trajectory도 확률이 작을 뿐 0이 되지는 않습니다. 따라서 demonstration에 있는 suboptimal한 trajectory를 억지로 설명하려 하지 않고, probability를 낮게 부여한 뒤 넘어갑니다. Noise에 더 robust해지는 거죠.

이제 해당 분포의 $w$만 fit해주면 reward를 복원 가능합니다. 이를 위해 MLE를 사용합니다. 

$$
L(w) = \frac{1}{m} \sum_{i} \log P(\tau_i; w) = \frac{1}{m} \sum_{i} (w^T \varphi(\tau_i) - \log Z(w))
$$

위 식의 $w$에 대한 gradient를 구해주면 다음과 같습니다.

$$
\nabla L(w) = \hat{\mu}_E - \mathbb{E}_{\tau \sim P(\cdot\,;\, w)}\!\left[\varphi(\tau)\right]
$$

결국에는 gradient가 expert feature expectation과 현재 distribution 하에서의 feature expectation을 맞추는 형태라서, apprenticeship learning과 동일한 목적이 probabilistic principle에서 유도됩니다. 대신 $w$는 하나로 정해집니다. 

참고로 실제 계산 시에는 $Z(w)$를 모르므로 distribution에서 바로 trajectory를 sample하지 않고, distribution의 $w$에 대응되는 policy를 구해 그 policy에서 trajectory를 sample합니다.

#### Algorithm

전체 알고리즘은 다음과 같습니다. 결국은 위에서 구한 gradient로 gradient ascent를 하는 것이 다인데, 그 component를 구하는 과정이 쉽지 않습니다.

![](01.png)

먼저 초기화된 weight와 미리 설정한 feature로 reward를 정의하고, 그에 대해 forward RL을 수행해 policy $\pi_w$를 얻습니다. 이후 $$\mathbb{E}_{\tau \sim P(\cdot\,;\, w)}\varphi(\tau)$$를 우리 데이터만으로 계산하기 위하여 '$\pi_w$를 따라갈 때 각 state를 얼마나 자주 방문하는지에 대한 분포'인 $D_w(s)$를 구합니다. 

이제 $$\mu_w = \sum_{s} D_w(s)\,\varphi(s)$$로 기댓값을 근사합니다. 모든 component를 구했으니, 드디어 gradient를 계산할 수 있습니다.

gradient ascent 과정에서는, 현재 분포의 $w$에 대응하는 policy $\pi_w$의 feature expectation을 expert에 맞춰 가도록 $w$를 업데이트합니다. 이걸 수렴할 때까지 반복합니다.

#### Properties and Limitations

정리하면, MaxEnt는 policy를 요약해버린 feature expectation을 최적화하는 apprenticeship learning과 달리, 전체 trajectory의 probability distribution인 $P(\tau)$를 다룸으로써 entropy를 도입 가능합니다. Feature expectation을 expert와 맞추는 distribution 중에서 가장 entropy가 큰 distribution을 고르게 되면, 그 형태는 boltzmann distribution으로 나오고, 그 distribution의 parameter인 $w$를 expert trajectory에 대한 MLE로 fit함으로써 최종 reward를 도출합니다.

앞서 말한 것처럼, MaxEnt IRL은 probabilistic semantics를 부여하여 suboptimal한 demonstrations에도 잘 작동합니다.

후속 연구에서는 feature를 직접 정의하지 않고, neural network를 통해 design하는 등 reward의 linear 제약을 해소합니다.

하지만 여전히 모든 iteration에서 forward RL을 해야 하기 때문에 계산이 너무 많다는 문제가 남아있습니다.
