---
title: "[RL] Imitation Learning (1)"
date: 2026-06-07T23:11:54+09:00
categories: ["강화학습"]
tags: []
summary: "이번 단원부터는 Imitation Learning이라는 새로운 패러다임을 공부합니다. 지금까지 배웠던 DQN, PG, PPO는 모두 agent가 exploration을 통해 좋은 reward를 주는 action을 우연히 발견하는 데에 의존합니다. 특히 로봇을 걷게 하는 등…"
canonicalURL: "https://velog.io/@sybyrr/RL-Imitation-Learning-1"
---

> Imitation learining (1) : Behavior Cloning

이번 단원부터는 Imitation Learning이라는 새로운 패러다임을 공부합니다. 

## 1. Motivation

지금까지 배웠던 DQN, PG, PPO는 모두 agent가 exploration을 통해 좋은 reward를 주는 action을 우연히 발견하는 데에 의존합니다. 

Exploration을 위해 사용하는 $\epsilon$-greedy 알고리즘, gaussian 등은 직접적으로 좋은 action을 가지도록 이끌지 않습니다. 따라서 RL은 수백만 개의 interaction을 요구하는 needle in the haystack 문제가 될 수밖에 없죠.

특히 로봇을 걷게 하는 등 action space가 매우 큰 task에서는 random exploration으로 목표 상태에 도달할 확률이 0에 가깝습니다. 이런 상황을 대부분의 sequence에서 reward가 0인 sparse reward task라고 하는데, 애초에 따라갈 gradient가 주어지지 않으므로 학습이 영원히 시작되지 않습니다. 

이렇듯 PPO 등의 알고리즘이 real world에서 잘 작동하기 위해서는 매우 세밀한 reward design이 필요합니다. 

Imitation Learning은 '이미 잘하는 법을 아는 task에서는 굳이 from scratch에서 학습시키지 말자'고 제안합니다. 걷는 것은 사실 사람이 훨씬 잘하죠. Expert인 사람에게서 얻은 data로 로봇에게 warm start를 제공하자는 겁니다. 

![](01.png)

그렇다면 expert knowledge를 어떻게 수집할 수 있을까요? 하나의 방법으로는 teleoperation이 있습니다. 사람이 직접 로봇을 제어해 깨끗한 로봇 trajectory를 얻는 거죠. 하지만 무거운 장비를 밖에서 들고 다닐 수도 없고, 전문적으로 로봇을 조종하도록 사람을 훈련시켜야 하기에 scalable하지 않습니다. 

## 2. Imitation Learning

Imitation learning (IL) 을 formal하게 정의하면 다음과 같습니다.

> Imitation Learning (IL) is the process of learning a policy $\pi_\theta$ that performs a task by observing demonstrations from an expert policy $\pi^*$

IL의 목적은 agent가 expert의 행동을 모방하도록 하는 것입니다. 이 과정에서 reward를 명시적으로 주거나 관찰하지 않습니다. 거의 supervised learning에 가까운 setup인데요, 각 state마다 얻은 expert의 action을 data로 사용합니다. 

![](02.png)

RL과 IL을 비교하면 다음과 같습니다. 핵심은 reward function으로 environment와 상호작용하는 대신 expert로부터 뽑아낸 제한된 data로 학습시킨다는 점입니다. 또 그러한 특성 때문에 필연적으로 generalization에 어려움을 겪는다는 문제점이 있습니다.

![](03.png)

IL의 종류는 크게 4가지입니다.

- Behavior Cloning (BC) : state에 대한 expert의 action을 offline supervised learning으로 직접 학습시키는 방법. 가장 단순하지만 state의 순차성을 무시한다는 특성 때문에 다양한 error가 발생함.
- Interactive IL (ex. DAgger) : BC를 online learning과 결합하여 확장한 방법론. agent가 environment와 직접 상호작용하면서 본인이 처한 state에 대해 online expert로부터 label을 얻음. BC의 가장 큰 문제점인 covariate shift를 해결함.
- Inverse RL (IRL) : raw data로부터 expert의 behavior를 설명 가능한 implicit reward function을 복원하는 방법. Reward function이 주어지면 그걸 이용해서 RL 시도.
- Generative Adversarial Imitation Learning (GAIL) : GAN과 비슷한 방법. policy는 generator 역할을 하고, discriminator가 agent와 expert의 state action distribution 차이를 최소화.

이 단원에서는 BC에 초점이 맞추어져 있고, 가장 쉬워 보이고 허점도 많아 보이지만 요즘 가장 널리 사용되는 방법론입니다. 

## 3. Behavior Cloning

BC는 IL의 가장 기본적인 subset입니다. task의 순차성을 무시하고, state마다 주어진 action을 이용해 supervised learning을 진행합니다. 

만약 expert 내부의 어떤 implicit function에서 도출된 (s,a) data로 학습한다면 그 function을 agent가 모방할 수 있게 되고, 따라서 agent의 observation만으로 task를 수행할 수 있다는 전제 하에서 실행합니다.

Loss function의 경우 supervised learning처럼 action space에 따라 MSE 또는 CE를 사용합니다. Optimization도 똑같이 Adam 등을 사용합니다. 

#### The Rationale for Learning from Human Demonstrations

그렇다면 이렇게 expert의 demonstration을 쓰는 것에 담긴 철학을 살펴보겠습니다. 만약 로봇을 걷게 하는 task에서 사람이 걷는 data를 demonstration으로 사용한다고 합시다.

여기서 사람으로부터 얻은 data는 생물학적으로 고도로 최적화된 trajectory입니다. 그리고 이는 복잡한 action space를 줄여주는 prior 역할을 하죠. 

BC의 입장에서는, trial-and-error 과정을 건너뛰어 복잡한 exploration 문제를 단순하고 효율적인 function approximation 문제로 바꾸어줍니다. 

물론 RL에서도 human demonstration을 사용할 수 있는데, 앞서 말했던 sparse reward task에 대해 macro-level guide를 제공합니다. 자세히는, policy를 initialize하는 데에 사용하거나 dense reward를 생성하는 데에 도움을 줄 수 있습니다. 

어쨌든, 어떤 task에 적용하든 human demonstration은 semantic, physical anchor를 제공함으로써 복잡한 robot learning을 '풀 수 있는 문제'로 만듭니다.  

#### Challenge of Human Videos

앞서 teleoperation은 scale up하기 어렵다고 했습니다. 따라서 그에 대한 대안으로 웹상에서 얻기 쉬운 RGB video(유튜브 등..)를 사용하기도 합니다. 

하지만 치명적인 단점이 두 개 있습니다. 첫 번째는 embodiment gap입니다. 예를 들어 사람의 영상으로는 손가락이 3개인 로봇을 훈련하기 쉽지 않습니다. 

두 번째는 Missing Action problem입니다. 기본적으로 유튜브 비디오는 로봇을 훈련하기 위해 만들어진 것이 아닙니다. Teleoperation에서는 joint position, joint rotation, torque 같은 low-level data를 쉽게 얻을 수 있지만, RGB video에는 이런 정보가 들어있지 않습니다. 영상에서 직접 볼 수 있는 건 pixel값, 즉 observation뿐이죠.

그나마 state는 어느 정도 복원할 수 있습니다. Motion Capture (MOCAP)를 쓰면 영상에서 사람의 joint position을 뽑아낼 수 있습니다. 

문제는 action입니다. 정작 로봇이 취할 low-level action(torque 등)은 영상에도, MOCAP 결과에도 들어있지 않습니다. 이렇게 빠진 action을 어떻게 채우거나 우회할지가 핵심이고, 크게 세 가지 패러다임이 있습니다.

- Inverse Dynamics Models (IDM) : $(s_t, s_{t+1})$에 대해 $a_t$를 출력하도록 train된 model. 추정한 action을 pseudo-label로 달아 BC에 사용
- Video-Driven Reward + RL : human video를 reference로 하여, reference와 robot의 state 간 거리를 reward로 하여 RL을 진행해 valid action을 추출.
- Foundation VLA Alignment : pretrained VLA model의 prior를 이용해 각 state에 대한 action을 도출.

여기서 한 가지 더 짚을 점이 있습니다. MOCAP으로 얻은 state는 physically plausible하지 않습니다. MOCAP은 관절이 '어디 있었는가'(kinematics)만 잡고 접촉이나 힘 같은 dynamics는 모델링하지 않기 때문입니다. 그래서 물체를 관통하거나, 물체를 잡고 있는데도 손가락과 물체가 떨어져 있는 현상이 생깁니다. 특히 monocular 영상에서 복원한 경우 이런 현상이 더 심해집니다. 이런 점이 로봇 훈련을 더 어렵게 만들죠.

## 4. Covariate Shift

BC는 일반적인 supervised learning과 달리 각 data point가 IID가 아니고, $s_t$에서 잘못된 action $a_t$를 실행했을 때 $s_{t+1}$에 직접적으로 영향을 줍니다.

다시 말해, Supervised learning에서는 n번째 data를 잘못 예측했다고 해서 n+1번째 data에 영향을 미치지 않습니다(Error Isolation). 하지만 robot learning에서는 하나의 action이 다음 state들의 분포를 결정한다는 feedback loop 특성이 있기 때문에 상당한 문제가 됩니다.

따라서 agent는 잘못된 action을 취했을 때 그것을 복구하는 방법도 학습해야 합니다.

문제는 BC의 특성상 주어진 expert의 data로 offline learning을 하는데, expert는 보통 잘못된 action을 취하지 않아서 깨끗한 trajectory만을 생성합니다.

![](04.png)

이렇게 깨끗한 trajectory만으로 학습된 agent가 만약 잘못된 action을 취해서 OOD state로 떨어졌다면, 그때부터는 연쇄적으로 failure에 빠집니다. expert의 trajectory에서는 recovery label도 주어지지 않죠. 따라서 최악의 경우 $O(T^2)$의 error growth를 가집니다. 

이렇게 한 번만 실수해도 학습이 붕괴되기 쉬운데, real world에서는 physical noise까지 더해져서 agent를 OOD state로 쉽게 빠지게 합니다. 

이렇게 training distribution과 testing distribution이 다른 현상을 Covariate shift라고 합니다. Training time에서는 expert가 방문한 state로 train하는데, 정작 test time에서는 agent가 본인의 policy로 직접 state를 방문합니다. 

제한된 data로는 agent의 policy가 expert의 policy를 완벽하게 재현할 수 없으니까 둘의 오차는 필연적이죠.

#### Error Growth

Covariate Shift가 왜 심각한 현상인지를 수학적으로 증명하기 위해 Supervised learning과 Behavior Cloning의 error growth에 대해 알아보겠습니다.

먼저 supervised learning의 경우, error가 각 time step에서 독립적으로 작동하기 때문에 실패하는 최대 step 수의 기댓값은 다음과 같습니다. 

$$
\text{Total Error}_{\text{SL}} \leq \sum_{t=1}^{T} \epsilon = T\epsilon = O(T\epsilon)
$$

여기서 $\epsilon$은 오류를 범할 확률입니다. Supervised learning은 linear error growth를 가집니다. 

Behavior Cloning의 경우, 상황이 다릅니다. 한 번 실수를 저질러서 OOD state에 빠지면, 최악의 경우 이후 state 또한 전부 실패합니다. 우리는 실패하는 최대 step 수의 기댓값을 측정하는 중이니까, OOD에 빠진 다음 step을 모두 1의 확률로 실패한다고 가정합니다. 

$$
\text{Total Error}_{\text{BC}} \leq \sum_{t=1}^{T} (\text{Probability of first mistake at } t) \times (\text{Number of remaining failed steps})
$$

$$
\text{Total Error}_{\text{BC}} \leq \sum_{t=1}^{T} \epsilon \times (T - t)
$$

우변을 풀어주면 다음과 같습니다.

$$
\sum_{t=1}^{T} \epsilon(T - t) = \epsilon\left[(T-1) + (T-2) + \cdots + 1 + 0\right]
$$

$$
\text{Total Error}_{\text{BC}} \leq \epsilon \frac{(T-1)T}{2} = \frac{\epsilon}{2}(T^2 - T) = O(T^2\epsilon)
$$

따라서 BC는 quadratic error growth를 가집니다. 

## 5. Recent Trends

앞으로 BC에서 진화한 여러 IL 방법론들을 배울 예정입니다. 하지만 요즘 VLA에서는 흥미롭게도 여전히 BC를 주로 사용합니다. (2026년 5월 기준)

BC는 직접 reward를 manual하게 조작할 필요가 없고, offline learning이기 때문에 large scale data들에 대해 environment와 상호작용하며 많은 시간을 소비할 필요가 없기 때문입니다. 

물론 covariate shift라는 커다란 문제가 있고, generalize에 어려움을 겪지만 large scale data로 해결하려는 추세입니다.
