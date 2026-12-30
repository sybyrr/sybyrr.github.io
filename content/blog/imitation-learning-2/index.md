---
title: "[RL] Imitation Learning (2)"
date: 2026-06-10T03:09:47+09:00
categories: ["강화학습"]
tags: []
summary: "이전 시간에 Behavior Cloning의 심각한 문제인 Covariate Shift에 대해 다루었습니다. Covariate Shift란, expert의 깨끗한 trajectory로 만들어진 training distribution과 agent가 직접 방문한 testing…"
canonicalURL: "https://velog.io/@sybyrr/RL-Imitation-Learning-2"
---

> Imitation learining (2) : DAgger

이전 시간에 Behavior Cloning의 심각한 문제인 Covariate Shift에 대해 다루었습니다. Covariate Shift란, expert의 깨끗한 trajectory로 만들어진 training distribution과 agent가 직접 방문한 testing distribution이 달라서 만들어진 문제였습니다. 

Agent가 한 번만 실수해서 OOD state로 빠지면 label이 없어서 arbitrary action을 반환하고, 그 action이 또 다시 나쁜 state를 부르는 feedback loop 때문에 error가 이차적으로 누적되었습니다 ($O(T^2\epsilon)$).

오늘 다룰 DAgger는 이 quadratic error를 linear bound로 복구시키는 것에 초점을 맞춥니다.

## 1. Motivation of Interactive Imitation Learning

BC는 offline training 절차를 가집니다. 즉, training data를 모으는 과정과 training 과정이 독립이고, train 이전에 dataset이 고정되어 있습니다. Agent와 달리 expert는 실수를 거의 하지 않으므로, train data는 recovery label을 구조적으로 가지기가 어렵습니다. 

애초에 training data는 expert로부터 수집했으니 train 당시에는 expert가 방문한 state distribution $d_{\pi^*}$ 위에서 loss를 최소화합니다. 하지만 test 성능을 결정하는 것은 agent가 방문하는 state distribution $d_{\hat{\pi}}$ 위에서의 loss입니다. 

둘의 분포가 다르므로, 아무리 좋은 network architecture를 쓰더라도 $d_{\pi^*}$ 위에서의 loss를 줄일 뿐 $d_{\hat{\pi}}$ 위에서의 loss를 줄이지는 못합니다. 그렇다면 유일한 방법은 data distribution 자체를 바꾸는 것이죠. Agent가 실제로 방문하는 state에서의 label이 필요합니다.

그걸 해결하기 위한 방법이 "Interactive" Imitation Learning입니다. 여기서는 expert가 training 당시에도 관여해서 agent의 state에 대한 label을 부여해줍니다. Data를 미리 고정시키지 말고, train 당시에도 계속 생성하자는 online learning의 sense를 부여하는 겁니다.

## 2. DAgger : Dataset Aggregation

DAgger는 2011년에 제안된 알고리즘입니다. Agent가 본인의 policy를 실행하도록 하고, 방문한 state를 expert에 넣어 label을 얻은 다음 new label들을 old data와 aggregate한다는 단순한 아이디어입니다. 이렇게 하면 점차 training distribution이 testing distribution에 가깝게 바뀌겠죠.

> DAgger is an iterative algorithm that trains a deterministic policy to achieve no-regret online learning

수학적으로 DAgger는 'No-Regret Learning'의 특성을 가지는데요, 이건 나중에 더 자세히 알아보겠습니다.

#### DAgger Algorithm

![](01.png)

DAgger의 알고리즘입니다.하나하나 풀어보겠습니다. 

**(line 1~2)** 먼저 expert의 trajectory로 구성된 offline dataset으로 initial policy를 학습합니다. (BC와 동일)

**(line 4~5)** Mixed control policy를 environment에 굴려서 T-step의 trajectory를 수집합니다. 이때 mixed control policy는 expert policy $\pi^*$와 agent policy $\hat{\pi_i}$의 linear interpolation으로 얻는데, 각 state에 대해서 $\beta_i$의 확률로 $\pi^*$에서 action을 뽑고, $1-\beta_i$의 확률로 $\hat{\pi_i}$에서 action을 뽑는 것과 수학적으로 동일합니다. 

학습 초반에는 agent의 policy가 불안정하므로 대부분의 행동을 expert에서 뽑기 위해 $\beta_i$가 1에 가깝지만, 학습이 진행될수록 0에 가깝게 decay시켜 agent에게 전권을 부여합니다. 

처음부터 agent policy만으로 굴리게 되면 우리가 원하는 '적당히 drift된' trajectory가 아니라 처음부터 완전하게 박살난 trajectory만 얻게 됩니다. 이렇게 박살난 trajectory는 training에 도움이 되지도 않을 뿐더러, 만약 실제 도로에서 자율주행차를 train한다면 큰 위험이 따르기도 하겠죠.

**(line 6~8)** 위에서 얻어낸 'agent가 실제로 방문한 state(drifted state 포함)'를 expert에게 먹여서, 각 state마다 optimal action을 반환합니다. 이렇게 새로 생긴 ${(s,\pi^*(s))}$를 기존 data에 concat해서, agent에게 '이런 state에서는 이렇게 행동해야 한다'는 지침을 줍니다. 

**(line 9~)** 이제 더 풍부해진 data로 agent를 다시 train합니다. 이 과정은 단순한 supervised learning (BC) 로 진행됩니다. data를 추가하고 다시 train하는 작업을 반복하다 보면 agent가 본인의 mistake로부터 recover하는 방법을 data로부터 점차 배우게 됩니다. 

DAgger의 loss function은 다음과 같습니다. 

$$
L_i(\pi) = \mathbb{E}_{s \sim d_{\pi_i}}\left[\ell(s, \pi)\right]
$$

'$\pi_i$가' 방문한 state에 대해서 $\pi_i$가 수행한 action과 expert의 정답 action과의 차이로 정의됩니다. Expert 분포 위에서 정의되는 BC의 loss function과 달리, 본인이 방문한 state distribution에 대해 계산됩니다.

#### Where is the expert policy $\pi^*$ from?

위 알고리즘은 전부 train 당시 expert policy에 실시간으로 접근이 가능할 때 성립합니다. 다시 말해 agent가 방문한 state에 대해서 바로바로 action을 반환할 수 있어야 합니다.

Expert의 출처는 보통 세 가지입니다.

- Legacy Algorithmic Oracles : MPC, $A^*$, RRT 등 back-end simulator를 통해 어떤 state에서도 mathematical GT를 반환 가능한 알고리즘. 단순한 task에서만 적용 가능.
- Privileged RL Experts : noiseless variable들을 input으로 하는 high-performance pre-trained PPO policy를 사용. Agent와 달리 더 정제되고 구체적인 input을 받음. 
- Active Human Teleoperation : 인간을 training loop에 개입시켜 label 생성하게 함. 

만약 state space나 action space가 너무 복잡해지면 사람이 쉽게 피로해지기 때문에, 보통 두 번째 선택지를 자주 사용합니다. 두 번째 선택지에서 DAgger를 적용하는 예시를 들어보겠습니다.

먼저 기본 전제는 expert(teacher)가 clean data(high-fidelity teleoperation data 등)를 받고, agent(student)는 easy-to-get data(single RGB image)를 받는 것입니다. Train time에는 같은 state에 대해 privileged input과 image가 동시에 제공되고, test time에는 image만 얻을 수 있다고 가정합니다. 즉 clean data는 train time에만 사용 가능하지만, 어차피 expert는 train time에만 접근 가능하면 되기 때문에 괜찮습니다. 

이렇게 세팅하는 이유는 target policy가 결국 real world에서 잘 작동하는 것을 원하기 때문입니다. Real world에서는 high-fidelity teleoperation data를 얻을 수 없으니까요.

당연히 여기서 바로 BC를 적용하면 실패합니다. Teacher와 student가 서로 다른 state distribution을 생성하므로, train distribution과 test distribution이 다른 covariate shift 문제가 발생하기 때문입니다. student가 받을 data에는 작은 오차도 포함되어 있을 거니까, OOD state를 방문하는 빈도도 더 높아집니다.

DAgger는 다음의 과정을 거쳐서 이 문제를 해결할 수 있습니다. 

- Step 1 : Teacher가 생성한 data로 학습된 student policy가 env와 상호작용해 rollout을 생성한다. 이때 student는 drifted state를 방문하게 된다.
- Step 2 : Messy state를 expert에게 투입시켜, 최대한의 정보를 사용해 correct label을 생성한다. 
- Step 3 : correct label이 포함된 data로 student를 재학습시켜, drifted state에서도 스스로 복구 가능하도록 한다.

결과적으로 target policy가 privileged 정보로 계산된 expert의 좋은 행동을 본인의 제한된 입력에서 재현하도록 학습되므로, test time에도 비싼 privileged 정보를 입력해줄 필요 없이 covariate shift를 효과적으로 깨뜨립니다. 

## 3. Why Does DAgger Work?

앞서 말했듯이, DAgger는 training distribution을 testing distribution에 점차 맞추어갑니다. 학습이 진행되면서 agent가 방문한 state에 대한 data가 expert가 방문한 state에 대한 data를 dominate하게 되죠. 결국 training data $\mathcal{D}$로부터 sample하는 것이 agent의 state distribution $d_{\hat{\pi}}$로부터 sample하는 것과 수학적으로 같아집니다.

좀 더 직관적으로는, expert의 trajectory만으로는 coverage가 부족한 data를 능동적으로 채우는 방법이 DAgger입니다. 요즘에 BC가 많이 쓰이는 이유가 엄청난 양의 data를 구할 수 있는 시대가 됐기 때문인데요, 애초에 coverage가 매우 넓은 data를 보유하고 있다면 굳이 능동적으로 채우지 않고도 좋은 policy를 학습시킬 수 있습니다. 

#### Mathematical foundation 

이제 DAgger가 수학적으로 어떻게 linear error bound를 만드는지 알아보겠습니다. DAgger의 loss function을 다시 확인합시다.

$$
L_i(\pi) = \mathbb{E}_{s \sim d_{\pi_i}}\left[\ell(s, \pi)\right]
$$

자세히 살펴보면, loss function은 $\pi_i$에 의해 결정됩니다. DAgger 알고리즘에서는 각 iteration마다 policy $\pi_i$를 통해 data를 새로 만드는데, 이때 어떤 policy를 따를지 미리 결정되어 있지 않고, 상수 $\beta_i$에 따라 policy가 결정됩니다. 

즉 새로운 training data가 어떤 distribution을 따를지는 policy를 굴려봐야 알 수 있고, loss function은 data distribution에 따라 다르게 정의되므로 결국 loss function은 policy를 뽑은 후에야 그 모양이 공개됩니다. 

Loss function을 미리 알 수 없는 상태에서 policy를 선택하는 것을 blind 상태에서 선택한다고 합니다.

이렇게 만든 data를 기존 data에 concat하여 새로운 policy $\hat{\pi_i+1}$를 학습합니다. 거시적으로 보면 old data에 새로운 data가 계속 합류하는 구조이고, $\mathcal{D} \cup \mathcal{D_i}$로 학습한다는 것은 $\mathcal{D}$의 loss function과 $\mathcal{D_i}$의 loss function의 합을 최소화하는 겁니다. 

> At each iteration, DAgger updates its parameter by choosing a new policy that minimizes the cumulative sum of all previously observed loss functions. 

이러한 구조를 FTRL(Follow-The-Regularized-Leader) 알고리즘이라고 부릅니다. FTRL은 No-regret이라는 중요한 특성을 가지고 있습니다. 

여기서 Regret이란, 실제 학습 당시 blind 상태에서 policy를 뽑았을 때 그 policy들이 평균적으로 저지른 mistake의 양과, 모든 loss function이 주어진 후에 사후적으로 고른 단 하나의 고정된 policy가 저지른 mistake 양의 차이를 의미합니다.

다시 말해 알고리즘이 각 step마다 실제로 행동한 policy들과 알고리즘이 처음부터 따랐어야 하는 하나의 policy 간 성능 차이입니다. 성능은 당연히 loss function으로 측정합니다.

No-regret이란 iteration 수가 많아지고 data가 많아짐에 따라 average regret이 0으로 수렴한다는 성질입니다. 수학적으로 표현하면 다음과 같습니다. 

$$
\frac{1}{N} \sum_{i=1}^{N} L_i(\pi_i) - \min_{\pi \in \Pi} \frac{1}{N} \sum_{i=1}^{N} L_i(\pi) \leq o(1)
$$

좌변이 regret의 양을 나타낸 것이고, 우변은 N이 커질 때 0으로 수렴합니다. 이때 $\Pi$ 안에 평균 loss가 $\epsilon$ 이하인 고정 policy $\pi$가 실제로 존재한다면, N이 커질 때 $\frac{1}{N} \sum_{i=1}^{N} L_i(\pi_i) \leq \epsilon$이 성립합니다. 참고로 이 부등식 자체는 "내 policy들의 평균 loss가 $\Pi$ 안 최선의 고정 policy의 평균 loss를 따라잡는다"는 상대적 보장일 뿐, loss의 절대적인 크기에 대해서는 아무것도 말해주지 않습니다.

즉 agent가 본인이 방문한 state distribution 위에서 내는 per-step 평균 loss가 $\epsilon$ 수준으로 유지됩니다. 핵심은 이 $\epsilon$이 expert 분포가 아니라 agent 자신의 분포 위에서 측정된 값이라는 점입니다. 그 덕분에 "한 번 실수해 OOD state로 빠지면 거기서 error가 폭증한다"는 BC의 이차 누적 메커니즘이 사라지고, 각 step이 독립적으로 $\epsilon$씩만 error에 기여합니다. 따라서 horizon $T$ 전체에 걸쳐 error가 선형으로만 합산되어, total error의 upper bound가 linear bound로 유지됩니다.

$$
\text{Total Expected Error} \leq O(T\epsilon)
$$
