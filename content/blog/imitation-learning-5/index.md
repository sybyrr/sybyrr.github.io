---
title: "Imitation Learning (5)"
date: 2026-06-14T23:33:36+09:00
categories: ["강화학습"]
tags: []
summary: "Policy는 observation을 action에 매핑하는 함수이고, action의 distribution을 반환합니다. 이때 대부분의 task에서 취할 수 있는 정답 action이 여러 개입니다. 이걸 mode가 여러 개인 multimodal 분포라고 합니다. 단순하게 MSE로…"
canonicalURL: "https://velog.io/@sybyrr/Imitation-Learning-5"
---

> Imitation learning (5) : Diffusion Policy and Planning


## 1. Motivation

Policy는 observation을 action에 매핑하는 함수이고, action의 distribution을 반환합니다. 이때 대부분의 task에서 취할 수 있는 정답 action이 여러 개입니다. 이걸 mode가 여러 개인 multimodal 분포라고 합니다.

단순하게 MSE로 최적화하는 Behavior Cloning의 경우, 그 특성상 가능한 정답 action들의 평균을 출력하도록 학습합니다. 정답 action들의 평균을 낸다고 해서 그 action도 정답이라는 보장이 없기 때문에, 그건 큰 문제입니다. 

우리는 observation이 주어졌을 때 가능한 모든 action을 나타내는 distribution이 필요하고, Diffusion은 그런 multimodal 분포를 잡아내는 데에 최적화된 방법론입니다. 따라서 이번 시간에는 diffusion을 이용해 policy를 학습하는 방법을 배웁니다. 

먼저 action들의 distribution을 모델링하는 diffusion policy를 다루고, 그 다음에 전체 trajectory를 모델링하는 diffusion planning을 다룹니다. 둘 다 conditional generative model이 학습한 multimodal 분포에서 하나의 action/trajectory를 sample하는 방식으로 진행됩니다. 

## 2. Diffusion Policy

#### Diffusion Recap

기존의 Diffusion은 forward process로 깨끗한 image에 점차 noise를 추가하고, reverse process에서 이미지에 섞인 noise를 예측함으로써 network를 학습시킵니다. 자세히는, 임의의 t를 골라서 특정 시점의 noisy sample $x_t$와 깨끗한 image 간의 noise vector를 예측한 다음 실제 noise $\epsilon$과의 차이를 최소화합니다.

$$
\mathcal{L} = \mathbb{E}_{t,\, x_0,\, \epsilon}\left[\left\| \epsilon - \epsilon_\theta(x_t, t) \right\|^2\right]
$$

실제 image를 생성할 때는 random noise에서 reverse process를 정해진 횟수만큼 실행시켜 이미지를 점점 깨끗하게 만듭니다. network가 학습하는 noise에서 mean vector가 계산되고, 그 mean을 가지는 gaussian에서 sample한 것이 다음 단계의 이미지라는 점이 중요합니다.

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left( x_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\, \epsilon_\theta(x_t, t) \right) + \sigma_t z, \qquad z \sim \mathcal{N}(0, \mathbf{I})
$$

학습 당시에는 깨끗한 image에서 추가된 noise vector를 예측하는데, 왜 test time에는 바로 sample을 뽑지 않고 여러 step을 밟는지 의아할 수 있습니다. 

Test time에는 실제 image가 GT로 존재하지 않으니 순수 noise에서 시작할 수밖에 없습니다. Network는 기본적으로 위의 MSE loss로 학습되니까, 추론 당시에 한 step에서 sample할 수 있는 image는 '$x_t$와 양립 가능한 모든 깨끗한 sample들의 평균'입니다. $t$가 크면 $x_t$와 양립하는 data가 너무 많아서 흐릿한 평균이 나오고, $t$가 충분히 작아져야 원본을 특정할 수 있습니다. 

또 다른 이유로는, 여러 step을 밟아야 diffusion network의 표현력이 커집니다. Inference의 한 step에서는 결국 하나의 gaussian 분포를 만들고 그 분포에서 sample해 이미지를 생성하는 것과 동일하므로 여러 번 적용한다는 것은 여러 개의 gaussian을 합성한다는 의미입니다. 이때 mean vector가 선형 함수라면 여러 개를 합성해봤자 unimodal gaussian밖에 만들지 못합니다. 우리가 mean vector를 neural network로 예측하기 때문에 합성할수록 표현력이 커지는 거고, 그 결과 최종 분포가 multimodal 분포를 표현할 수 있습니다. 최종 분포에서 sampling하는 것이 곧 multimodal 분포에서 sampling하는 거죠.

#### Diffusion Policy : Idea

위에서 봤던 식에서는, $x_0$가 이미지라고 한정하지 않습니다. 따라서 diffusion policy는 data를 sequence of robot actions로 정의하고, noisy한 action sequence를 clean action sequence로 denoise하는 문제로 변환합니다. 

추가적으로, image generation에서 prompt를 prior로 집어넣듯이, 여기서는 observation을 condition으로 정의합니다. 

Diffusion Policy의 problem setup은 다음과 같습니다.

- Input : 최근의 observations (recent camera images and robot states)
- Output : 미래의 action chunk (단일 행동이 아니라 이후에 진행할 여러 행동들을 순서대로 출력)
- 실행 : predict a chunk, execute first few actions, then replan with the newest observation

여기서 유심히 봐야 할 건 action을 여러 개 예측한다는 점과, 그걸 모두 쓰지는 않는다는 점입니다. 먼저 action을 하나만 예측하지 않고 chunk 단위로 예측한다는 점에서 consistency를 유지하고, 여러 action chunk 중 초반에 등장하는 action들만 실행 후 새로운 observation으로 다시 예측한다는 점에서 반응성을 강화합니다. 

이제 policy는 observation을 condition으로 하는, action sequence에 대한 generative model이 됩니다. $p(A_t|O_t)$

#### Diffusion Policy : Training & Inference

학습 방식은 observation이 추가된 DDPM과 거의 동일합니다. 먼저 teleoperation data 등으로 clear action chunk를 만든 다음에, noise를 추가하는 forward process를 거치고, network에게 noise를 예측하도록 학습시키는 reverse process를 거칩니다.

$$
\mathcal{L} = \mathbb{E}_{k,\, A_t^0,\, \epsilon}\left[\left\| \epsilon - \epsilon_\theta(O_t, A_t^k, k) \right\|^2\right]
$$

Loss에 observation이 추가되었으니, network가 observation에 맞추어진 action sequence를 출력하도록 학습됩니다. 참고로 여기서는 $k$가 denoising step을 의미하고, $t$는 sequence에서의 time step을 의미합니다. Reward도 없고, environment interaction도 없는 명백한 imitation learning 목적함수죠.

Inference time에는 순수한 noise에서 시작해 정해진 $K$ step만큼 denoise합니다. 

$$
A_t^{k-1} = \alpha\left( A_t^k - \gamma\, \epsilon_\theta(O_t, A_t^k, k) \right) + \mathcal{N}(0, \sigma^2 \mathbf{I})
$$

DDPM과 같이 mean vector가 neural network에서 나오는 여러 gaussian 분포를 합성하기 때문에 최종 분포에서 sampling할 당시에 multimodal 분포에서 sampling하는 효과를 볼 수 있습니다.

Mean vector가 그럴듯한 action 쪽으로 당기는 역할이고, 그 뒤의 noise가 sampling 효과를 주어서 initial noise에 따라 서로 다른 valid action을 생성하는 multimodality를 보존합니다. 각 rollout마다 그럴듯한 mode 중 하나에 수렴하고, 어디에 수렴할지를 noise가 정해준다고 이해하면 되겠습니다.

알아두어야 할 점은, 여기서는 observation이 condition으로만 주어지고 denoise하지 않습니다. 다음에 살펴볼 Diffusion Planning은 state 자체도 함께 denoise한다는 점에서 차이를 보입니다.

#### Algorithm

![](01.png)

Algorithm은 위에서 봤던 과정과 다르지 않습니다. Training 당시에 reverse process로 network를 학습시키고, pure noise에서 denoising network를 $K$번 적용하는데, 이때 sample된 action chunk 중 앞의 몇 개만 실행하고 다시 새로운 observation으로 denoise합니다. 

#### Conclusion

정리해보자면, Diffusion Policy는 그 특성상 multimodal 분포를 표현 가능합니다. 따라서 averaging problem을 정면으로 해결합니다. 또, GAN과 같은 불안정한 architecture를 사용하지 않아 안정적면서도 robust합니다. 풍부한 observation을 받아도 자연스럽게 처리 가능하고 high-dimensional action을 잘 처리한다는 장점이 있습니다.

하지만 각 action chunk마다 여러 번의 denoising을 거쳐야 하므로 inference가 느리고, IL 특성상 demonstration quality에 성능이 제한된다는 단점이 있습니다. 어디서도 reward의 신호를 받지 않으니까, diffusion policy에서 sample된 action은 expert의 distribution에서 뽑은 것과 비슷해질 뿐 reward가 높음을 보장하지는 않습니다. 이로 인해 behavior cloning처럼 OOD state에서 스스로 복구하지 못하는 모습을 보입니다.


## 3. Diffusion Planning

#### Motivation 

Diffusion Policy는 지금 당장 주어진 state에 대해 무엇을 해야 하는지에 답했다면, diffusion planning은 목표까지 가는 전체 state, action sequence가 무엇인지에 답합니다. 

그래서 생성하는 대상도 달라집니다. diffusion planning은 action chunk가 아니라 state와 action을 모두 포함하는 전체 trajectory를 한 번에 생성합니다. state와 action을 묶어서 한 번에 생성하므로, 모든 step이 consistent하고 한 step씩 굴릴 때처럼 error가 크게 누적되지 않는다는 장점이 있습니다. 

Diffusion Planning에는 두 가지 방법론이 소개되는데, 2022년 ICML에서 소개된 Diffuser와 2023년 ICLR에서 소개된 Decision Diffuser입니다.

### Diffusion Planning (1) : Diffuser

Diffuser는 trajectory를 state와 action이 각각 시간에 대해 stack된 2D array로 취급하고, 이 array를 denoise하려고 합니다.

![](02.png)

state와 action을 동시에 denoise하니까, $s_1$ 다음에 $s_2$가 동역학상 말이 되는지와 $s_1$에서 $a_1$을 했을 때 정말 $s_2$로 가는지를 함께 배울 수 있습니다. Physically plausible한 trajectory를 implicit하게 배울 수 있는 거죠. 

#### Diffuser : Training & Inference

Diffuser는 trajectory에 대해 평범한 diffusion model을 학습합니다. 여기서는 diffusion policy와 같이 아무런 reward 신호 없이, expert의 trajectory를 따라하도록 학습됩니다. 다만 다른 점은, 여기서는 unconditional distribution을 배운다는 점입니다.

Diffusion policy에서는 observation을 condition으로 취급했죠. 하지만 여기서는 state 자체도 함께 denoise할 대상입니다. 

여기까지만 보면 diffusion policy와 denoise하는 대상만 다를 뿐, 별다른 차이점이 없어 보입니다. 하지만 diffuser에서는 sampling 당시에 expert와 비슷할 뿐 아니라 실제로 return이 높은 trajectory를 출력하고자 합니다. 

그걸 실현하는 것이 바로 classifier-guidance입니다. 각 step마다 denoiser를 return이 높은 쪽으로 조금씩 steer하는 거죠. 우선 return을 다음과 같이 정의합니다.

$$
J(\tau) = \sum_{t=0}^{T} \gamma^t\, r(s_t, a_t)
$$

이제 trajectory를 입력으로 하여, 'high-return일 score'를 예측하는 별도의 classifier를 학습합니다. 이제 denoiser는 각 step마다 다음과 같은 gradient를 받습니다. 

$$
\nabla_\tau \log p(\tau \mid y) = \nabla_\tau \log p(\tau) + \nabla_\tau \log p(y \mid \tau)
$$

첫 번째 항은 unconditional diffusion에서의 gradient이므로 plausibility가 높은 쪽으로 당기고, 두 번째 항은 classifier의 현재 시점 trajectory에 대한 gradient이므로 return이 높은 쪽으로 당깁니다. 

Classifier는 'trajectory가 high-return일 score'를 예측하도록 학습되었으므로, classifier의 trajectory에 대한 gradient는 '해당 trajectory가 high-return일 score를 가장 빠르게 올리는 방향'입니다. 즉, $\tau$의 각 s,a를 어느 쪽으로 움직이면 return score가 올라가는지에 대한 정보를 담고 있습니다. 

중요한 점은, 높은 return 쪽으로 당기는 정보가 sampling 시점에 들어온다는 것과, 그걸 위해서 새로운 classifier를 train한다는 겁니다.

#### Algorithm

![](03.png)

추가된 사항은 inpainting입니다. Inpainting이란 trajectory에서 고정시킬 부분을 미리 채워넣는 방식입니다. starting state 또는 goal state를 정의해놓을 수 있습니다. Condition이 이 시점에서 들어오는 거죠.

전체 알고리즘을 살펴보면, $P(\tau)$와 return model $J$를 학습시킨 뒤에, inpainting으로 특정 state를 고정시키고 sample할 때마다 각 denoising step에서 guidance gradient를 더해줍니다. 그리고 매 denoising step 끝마다 다시 fixed state를 복원하는데, 우리가 고정시킨 state가 흐트러지지 않도록 보정시키는 겁니다.

Trajectory가 생성되면, 생성된 trajectory의 첫 번째 action만 실행 후 새로운 state에서 다시 plan을 시작합니다. 

### Diffusion Planning (2) : Decision Diffuser

Diffuser에는 두 가지의 문제가 있습니다. return gradient를 계산하기 위해서 새로운 모델을 학습시켜야 한다는 점과 state, action 중 action이 너무 noisy해서 모델링하기 어렵다는 점입니다.

Decision Diffusion은 각각의 문제를 해결하기 위한 방법을 제시합니다.

첫 번째 문제는 return gradient를 계산할 때 별도의 classifier를 사용하지 않는 classifier-free guidance(CFG)로 해결하고, 두 번째 문제는 state만 diffusion 후 action은 state로부터 복원함으로써 해결합니다. 

CFG를 사용함으로써 diffusion planning을 다시 conditional generative modeling으로 바꿔주는데, 이건 나중에 다시 언급하겠습니다.

#### Classifier-Free Guidance

CFG는 denoising network 하나만 사용하되, 같은 denoiser가 condition이 있어도, 없어도 작동하도록 학습시킵니다. 여기서 condition은 return, skill, constrain 등 여러 가지를 사용 가능합니다.

sampling 당시 다음과 같이 두 가지의 prediction을 합쳐서 사용합니다.

$$
\hat{\epsilon} = \epsilon_\theta(x_k, k, \varnothing) + w\left( \epsilon_\theta(x_k, k, c) - \epsilon_\theta(x_k, k, \varnothing) \right)
$$

두 번째 항이 핵심인데, condition과 함께 예측한 값에서 condition 없이 예측한 값을 빼줍니다. 즉 $\epsilon_\theta(x_k, k, c) - \epsilon_\theta(x_k, k, \varnothing)$는 'condition $c$ 쪽으로 가려면 얼마나 방향을 틀어야 하는가'를 나타내고, $w$는 그 방향으로 얼마나 세게 밀 것인가를 결정합니다. $w$가 클수록 $c$를 더 공격적으로 맞추는 방향으로 분포가 형성됩니다.

#### State plus Inverse Dynamics

아까 말했듯이, decision diffuser는 noisy한 action 대신 state만 diffuse합니다. 그 다음, 생성된 state를 이용해 사이사이의 action을 inverse dynamic model로 복원합니다. 이렇게 state-action pair를 예측하는 문제를 state와 action으로 쪼갬으로써 더 문제를 쉽게 만듭니다.

#### Conditions

Decision Diffuser에서는 return이 높은 방향으로 trajectory를 sampling하기 위해 별도의 classifier를 train하지 않고 같은 model을 두 가지 방향에서 모두 작동하도록 학습시킵니다. 

Sampling 당시에 같은 model을 사용하되 condition만 갈아끼워 sampling하면 되니까, condition으로 return뿐 아니라 constraints(특정 구역 안에 머물도록 유도), skill(특정 행동을 하도록 유도) 등을 모두 사용 가능한 flexibility를 가집니다.

학습 때 여러 종류의 condition으로 학습시키면, sampling 당시 그 범위 내에서 조건을 바꿔가며 서로 다른 종류의 trajectory를 만들 수 있다는 뜻입니다.

#### Algorithm

![](04.png)

여기에서 diffusion model이 어떻게 condition 있이도, 없이도 작동 가능한지 그 trick이 나오는데요, 학습 당시에 condition을 random하게 drop하면서 학습시킵니다. 이러면 test 당시에 어떤 $c$가 들어오든 그에 맞는 trajectory를 뽑는 능력을 얻을 수 있죠.

여기서도 planning을 한 번 하면, 처음 한 개의 action만 사용하고 다시 replan하는 절차를 반복합니다.

## Conclusion

![](05.png)

classifier guidance로 return을 condition하고, start와 goal은 inpainting으로 condition하는 diffuser와 달리, decision diffuser는 $c$ 입력 하나로 통일해 flexibility를 가집니다.

![](06.png)

Diffusion Policy와 달리, Diffusion Planning은 sampling 당시 reward 신호를 사용합니다. PPO 등의 알고리즘을 사용하지 않고서도요. Environment와 상호작용할 필요가 없으니까, IL과 같은 offline RL setup에 완벽하게 들어맞습니다. 하지만 본질적으로 data의 quality를 능가하는 trajectory를 생성할 수 없다는 점이 한계입니다.
