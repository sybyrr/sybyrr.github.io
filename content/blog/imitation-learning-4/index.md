---
title: "Imitation Learning (4)"
date: 2026-06-14T19:18:49+09:00
categories: ["강화학습"]
tags: []
summary: "저번 단원에서 다루었던 Inverse RL의 두 가지 방법은 모두 매 iteration마다 forward RL을 반복해야 한다는 문제가 있었습니다. 이번에 다룰 GAIL은 reward recovery라는 중간 단계를 건너뜀으로써 그 문제를 해결하려고 합니다. MaxEnt IRL은…"
canonicalURL: "https://velog.io/@sybyrr/Imitation-Learning-4"
---

> Imitation learning (3) : GAIL

저번 단원에서 다루었던 Inverse RL의 두 가지 방법은 모두 매 iteration마다 forward RL을 반복해야 한다는 문제가 있었습니다. 이번에 다룰 GAIL은 reward recovery라는 중간 단계를 건너뜀으로써 그 문제를 해결하려고 합니다. 


## 1. Motivation

MaxEnt IRL은 reward function을 복원한 후 그걸 이용해서 policy를 얻습니다. 그런데 우리의 최종적인 목표가 'expert처럼 행동하는 policy 만들기'라면, reward는 추가적인 by-product일 뿐입니다. 게다가 그 reward는 매 iteration마다 forward RL을 필요로 합니다.

그렇다면 다음과 같은 의문이 생깁니다.

> reward 없이, expert의 state-action distribution에 policy를 바로 맞출 수는 없을까?

GAIL (Ho and Ermon, 2016)에서 이 문제를 GAN으로 해결합니다.

## 2. GAIL

GAIL의 목표는 agent의 state-action distribution과 expert의 state-action distribution을 가깝게 만들자는 겁니다. 이걸 GAN 구조로 풀어냅니다.

- policy $\pi$ generator : (s,a) sample 생성
- discriminator $D$ : expert 또는 generator의 (s,a) sample을 받아, 그것이 expert의 sample인지 generator의 sample인지 구분

이때 policy는 discriminator를 속이도록, 즉 expert의 것인지 본인의 것인지 구분하지 못하도록 update되고, discriminator는 sample을 더 잘 구분하도록 binary classification으로 학습됩니다. 

균형점에서 discriminator가 sample이 어느 쪽에서 왔는지 구분하지 못한다면(어느 sample을 주든 0.5를 뱉는다면), policy가 expert를 모방하도록 잘 학습된 것입니다. 학습 당시에 명시적인 reward function이 정의되지 않고, discriminator의 output이 reward signal의 역할을 합니다.

#### Training GAIL

GAIL의 목적함수는 원조 GAN의 목적함수에서 '실제 sample'을 expert sample로 바꾸고, generator를 policy $\pi$로 바꾼 것입니다. 

$$
\min_{\pi} \max_{D}\ \mathbb{E}_{(s,a)\sim\pi}\big[\log D(s,a)\big] + \mathbb{E}_{(s,a)\sim\pi_E}\big[\log(1 - D(s,a))\big] - \lambda H(\pi)
$$

$D(s,a)$는 $(s,a)$가 policy $\pi$에서 왔을 확률을 의미합니다. 또 원래 GAN 식에는 없던 entropy bonus $-\lambda H(\pi)$가 추가되었는데, $\pi$에 걸려 있는 식이므로 entropy가 커지는 방향으로 작용합니다. 따라서 policy가 너무 하나의 행동만 선택하지 않고 여러 가지 행동에 확률을 남겨두도록 유도합니다. MaxEnt IRL에서의 정신이 여기서도 이어지는 거죠. 이렇게 해주면 일찍부터 policy가 하나의 행동만 선택해서 학습이 붕괴되는 현상을 막을 수 있습니다. 

여기서 중요한 점이 있는데, policy $\pi$가 원조 GAN과 달리 backpropagation으로 업데이트될 수 없다는 겁니다. environment와 상호작용을 거쳐서 sample을 생성하기 때문입니다. 그래서 RL을 통해서 최적화해야 합니다. 

RL을 하려면 reward가 필요한데, 앞서 우리는 discriminator의 output을 reward로 쓰기로 했죠. 따라서 $-\log D(s,a)$가 reward function으로 사용됩니다. 만약 discriminator가 policy에서 왔다고 강하게 예측할수록, $D$가 1에 가까워져서 reward는 0에 수렴합니다. 반대로 discriminator가 expert에서 왔다고 강하게 예측할수록($D \rightarrow 0$, discriminator가 속아 넘어갔다는 뜻이므로 reward는 높아집니다.

#### Algorithm

이전 IRL과 똑같이 RL로 policy를 최적화해야 하는데, 어떻게 그 비용을 줄일 수 있을까요? 알고리즘을 살펴보겠습니다. 

![](01.png)

먼저 expert로부터 '진짜 sample'을 만들고, policy를 초기화한 후, environment에서 굴려 '가짜 sample'을 만듭니다. 만들어진 두 종류의 sample을 구분하도록 discriminator를 먼저 train합니다. 

이제 학습된 discriminator의 output으로 각 시점의 reward를 계산합니다. 말했듯이, discriminator가 속아넘어갔을 때의 reward가 높습니다. 그리고 PPO를 **단 한 step만** 진행해 policy를 update합니다. 

왜 한 step만 진행해도 되는지가 핵심인데, MaxEnt에서는 현재 policy 또는 distribution의 feature expectation을 구해야만 reward를 update할 수 있었습니다. 그런데 그 feature expectation을 구하는 식이 reward에 정확히 대응하는 policy를 구해야만 수학적으로 성립하고, 따라서 RL을 끝까지 최적화해야 합니다. 

하지만 GAIL에서는 그런 수학적인 조건이 없는 minimax 게임을 수행합니다. 따라서 매 step마다 policy를 완벽하게 최적화시킬 이유가 없고, 결국 forward RL을 매번 끝까지 해야 하는 computational cost를 줄일 수 있습니다. 

#### Practical Notes

GAIL에 대한 여러 가지 팁입니다.

- Discriminator는 거대할 필요 없이, $(s,a)$를 받는 small MLP면 충분합니다. 
- Discriminator가 너무 고도화되면 policy가 받을 reward 신호가 없어지고, 너무 약하면 reward가 쓸모 없어집니다. 따라서 $D$에는 gradient penalty를 주는 등 balance를 맞추기 위한 방법들이 존재합니다.
- Entropy bonus는 일찍부터 policy가 무너져 버리는 것을 막는 데에 효과적입니다.
- GAIL은 expert의 data가 적어도 되지만, $\pi$를 업데이트하기 위해서 매 iteration마다 environment와 상호작용이 필요합니다. 따라서 sample efficiency가 좋지 않습니다. 


## 3. Conclusion

지금까지 배운 IL 방법론들의 비교입니다. 

![](02.png)

중요한 건 GAIL은 reward를 discriminator의 output으로 implicit하게 복원한다는 점입니다. 또 inner-loop RL을 매번 끝까지 최적화시킬 필요가 없어서 빠릅니다. 다만 아까 다룬 sample inefficiency와 GAN의 불안정성이 단점이 되겠습니다. 

GAN은 원래 image generation 분야에서 사용되었고, 나중에는 diffusion이 주류가 되었죠. 따라서 다음에 배울 내용도 diffusion으로 policy를 고도화시키는 방법론입니다.
