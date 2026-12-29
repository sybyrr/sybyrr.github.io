---
title: "[RL] 7강 Dynamic Programming"
date: 2026-03-21T22:19:09+09:00
categories: ["강화학습"]
tags: []
summary: "Dynamic Programming은 복잡한 문제를 풀기 위해 개발된 절차입니다. 위의 세 단계를 거쳐 주어진 문제를 해결합니다. Dynamic Programming은 복잡한 문제를 단순한 문제로 바꾸어 효율적으로 직접 계산하는 'Planning' 방식입니다. 반면에 나중에 배울…"
canonicalURL: "https://velog.io/@sybyrr/RL-7강-Dynamic-Programming"
---

> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다.

## 1. Dynamic Programming

Dynamic Programming은 복잡한 문제를 풀기 위해 개발된 절차입니다. 

- Substructure : 복잡한 문제를 작은 여러 개의 작은 문제로 분할한다.
- Table Structure : 작은 문제들을 풀어놓은 solution을 table에 저장하여 재사용 가능하도록 한다.
- Bottom-up Computation : 작은 문제들의 solution을 결합하여 복잡한 문제의 solution을 도출한다.

위의 세 단계를 거쳐 주어진 문제를 해결합니다. Dynamic Programming은 복잡한 문제를 단순한 문제로 바꾸어 효율적으로 직접 계산하는 'Planning' 방식입니다. 반면에 나중에 배울 Reinforcement Learning은 직접 계산하지 않고, 컴퓨터가 학습할 수 있도록 만들어주는 'Learning' 방식입니다.

Dynamic Programming은 다음의 두 가지 조건을 모두 만족하는 문제에서 사용합니다.

- Optimal substructure : 원본 문제의 optimal solution은 작은 문제들의 optimal solution으로부터 해결될 수 있다.
- Overlapping sub-problems : table에 저장된 작은 문제들의 solution은 여러 번 사용된다. 

앞서 정의해둔 MDP는 위 두 조건을 모두 만족합니다. 먼저 bellman equation을 통해 여러 문제들로 분할할 수 있고, value function의 재귀적인 정의를 이용하여 sub-problem들의 solution을 저장하고 재사용합니다.

DP는 기본적으로 Known MDP에서 수행하는 절차이므로, 여러 가지 한계가 동반될 수밖에 없습니다. 대표적으로 세 가지의 한계점이 있습니다.

- 계산복잡도 : 복잡한 문제를 sub-problem들로 분할했으나, sub-problem 자체도 너무 복잡할 수 있다.
- 차원의 저주 : State space가 너무 커지면 table에 기록할 수 없다.
- 환경에 대한 완벽한 정보가 필요하다.

나중에 배울 RL은 경험적으로 얻어진 sample data를 통해서 return을 계산하고, 그걸 최대화하는 쪽으로 policy를 업데이트합니다. 전체 환경으로 계산하는 것이 아니라 sample data로만 계산하기 때문에 계산복잡도에서 벗어날 수 있습니다. Neural network를 사용하는 Deep RL로 들어가면 차원의 저주도 해결할 수 있습니다.
