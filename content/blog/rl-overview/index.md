---
title: "[RL] 1강. 강화학습 개요"
date: 2026-03-11T21:36:08+09:00
categories: ["강화학습"]
tags: []
summary: "Reinforcement Learning은 Supervised learning, Unsupervised learning과 함께 머신러닝의 세 가지 패러다임 중 하나입니다. RL은 지도학습, 비지도학습과 달리 미리 주어진 데이터가 없습니다. 대신 로봇(agent)이 직접…"
canonicalURL: "https://velog.io/@sybyrr/RL-1.-강화학습-개요"
---

> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다. 

Reinforcement Learning은 Supervised learning, Unsupervised learning과 함께 머신러닝의 세 가지 패러다임 중 하나입니다.

RL은 지도학습, 비지도학습과 달리 미리 주어진 데이터가 없습니다. 대신 로봇(agent)이 직접 환경(environment)과 상호작용하여 스스로 데이터를 쌓아갑니다.

이때 agent는 특정 state에서 어떤 action을 취할지 결정해야 합니다. 그리고 각 action마다 reward를 얻게 되죠. 

주어진 state에서 어떤 action을 할지 매핑해 놓은 규칙이나 확률 분포를 policy라고 합니다.

<p align="center">
  <img src="01.png" width="500">
</p>

Agent는 reward를 최대화하기 위해 다음의 두 과정을 반복합니다.

1. policy evaluation : total reward 계산
2. policy improvement : total reward를 maximize하는 쪽으로 policy 개선

궁극적으로는 우리가 원하는 방향으로 좋은 policy를 학습하는 것이 강화학습의 목표입니다. 만약 로봇이 걸을 수 있도록 하려면 넘어졌을 때 나쁜 reward를, 넘어지지 않고 잘 걸어갈 때 좋은 reward를 주면 되겠네요.

참고로 reward가 있어야만 로봇이 action의 긍/부정 여부를 확인할 수 있기 때문에 reward를 얻을 때까지 feedback은 지연됩니다.

하지만 전통적인 RL만으로는 한계가 있습니다. 만약 로봇의 관절을 하나의 state variable이라고 한다면, 그 관절 하나가 움직일 수 있는 각도에 따라서도 state가 나뉘겠죠. 1도에서 90도까지 움직일 수 있다고 가정하면 관절 하나당 90개의 state를 가질 수 있습니다. 10개라면 총 $90^{10}$개의 state가, 100개라면 $90^{100}$개의 state가 나오겠네요. 

이렇게 어마어마한 양의 state를 관리하기 위해서는 Deep learning의 도움이 절실합니다. Deep learning은 고차원의 데이터에서 low-dimensional feature를 추출할 뿐 아니라, 복잡한 함수를 근사할 수 있으니까요.

Deep learning algorithm과 Reinforcement learning을 결합한 것이 바로 Deep reinforcement learning입니다. 

DRL이 학계에서 유명해지게 된 계기는 DQN(2013), 일반 사람들에게도 유명해지게 된 계기는 AlphaGo(2016)라고 합니다. 특히 알파고는 CNN과 RL을 결합시킨 모델이라고 하니 나중에 꼭 논문을 읽어봐야겠습니다.
