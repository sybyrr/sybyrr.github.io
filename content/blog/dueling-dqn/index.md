---
title: "[RL] 20강. Dueling DQN"
date: 2026-04-05T00:24:39+09:00
categories: ["강화학습"]
tags: []
summary: "Dueling DQN은 이름처럼 2갈래의 network로 이루어져 있습니다. 그 이유는 atari game에서 어떤 action을 취하든 environment에 영향을 미치지 않는 경우가 꽤나 많기 때문입니다. 다음은 atari game 중 enduro라는 게임인데, 다른 차들을…"
canonicalURL: "https://velog.io/@sybyrr/RL-20강.-Dueling-DQN"
---

> 해당 포스트는 고려대학교 수학과 오승상 교수님의 [유튜브 강의](https://www.youtube.com/playlist?list=PLvbUC2Zh5oJtYXow4jawpZJ2xBel6vGhC) 및 [강의자료](https://dlmath-lab.github.io/for_students.html)를 기반으로 작성하였습니다.

## 1. Dueling DQN

Dueling DQN은 이름처럼 2갈래의 network로 이루어져 있습니다. 

![](01.png)

각각은 advantage 함수인 $A(s,a)$와 state value $V(s)$를 출력합니다. 두 network는 같은 CNN encoder를 공유하고, 서로 다른 파라미터로 이루어진 FC layer를 통과 후, 마지막에 aggregator를 이용해 Q value로 합쳐집니다. 다시 합쳐주는 이유는 action을 선택하고 target을 계산하는 데에 Q값이 필요하기 때문입니다.

$$
Q(s,a)=V(s)+A(s,a)
$$

여기서 advantage function은 by definition $A(s,a) = Q(s,a)-V(s)$ 입니다. $V^\pi(s) = \mathbb{E}_{a \sim \pi(s)}\left[ Q^\pi(s, a) \right]$이므로 advantage function 값이 양수라면 평균보다 좋은 action이고, 음수라면 평균보다 나쁜 action입니다.

참고로 $V(s)$는 scalar 값으로 나오고, $A(s,a)$는 action 개수만큼의 크기를 가진 vector로 나옵니다. 

### Why V-value?

$V(s)$는 특정 state에서 취할 수 있는 모든 action에 대해 그 state가 얼마나 유망한지를 나타내는 값입니다. 앞선 챕터에서 Q-value는 각 action이 얼마나 좋은지를 알 수 있기 때문에 RL에서 이점이 있다고 했는데요, 여기서 굳이 V-value를 직접적으로 학습하는 이유는 무엇일까요?

그 이유는 atari game에서 어떤 action을 취하든 environment에 영향을 미치지 않는 경우가 꽤나 많기 때문입니다. 다음은 atari game 중 enduro라는 게임인데, 다른 차들을 피해서 결승점에 먼저 도달하는 것이 목적인 게임입니다. 특정 state에서 value network와 advantage network가 어느 부분에 집중하는지를 빨간색으로 나타냈습니다.

<p align="center">
  <img src="02.png" width="400">
</p>

위쪽 그림에서, value stream은 현재 상황이 얼마나 좋은지를 나타내야 하므로 시야에 다른 차가 있는지 확인하고, 그 차에 집중합니다. 반면에 advantage stream은 바로 앞에 차가 없기 때문에 당장은 어떤 action을 취하든 상관 없습니다. 따라서 특별히 주목하는 부분이 없죠.

아래쪽 그림의 advantage stream에서는 바로 앞에 피해야 할 위험요소가 존재하기 때문에, 그 부분을 집중적으로 보고 있음을 알 수 있습니다. 해당 차의 위치에 따라서 어떤 action이 좋은지 결정되기 때문이죠.

어쨌든, enduro game에서는 충돌할 만한 상황이 있을 때만 Q-value가 필요합니다. 그 외의 상황에서 모든 action에 대한 Q값을 계산하는 것은 불필요합니다. Dueling DQN은 $V$ 자체를 별도로 평가함으로써 이러한 낭비를 줄입니다.

또 Regular DQN에서는 Q값을 업데이트할 때 같은 state의 다른 action에 대한 Q값은 변하지 않습니다. 반면에 dueling DQN에서는 Q값을 한 번 update할 때마다 $V(s)$도 함께 update되므로 해당 state의 모든 action에 대한 Q값이 간접적으로 개선되어 학습이 빨라진다는 장점이 있습니다.

### Identifiability issue

$V(s)$와 $A(s,a)$를 따로 계산하고 하나로 합치는 방식에는 구조적인 문제가 있습니다. 이전에도 다루었던 내용인데, 하나의 Q값에 대해서 $V(s)$와 $A(s,a)$가 unique하지 않습니다.

$$
Q(s,a)=V(s)+A(s,a)
$$

예를 들어, 특정 행동을 했을 때 Q값이 10이라고 가정합시다. 이때 V와 A의 조합이 4, 6이든, 3, 7이든, 심지어는 9, 1이든 loss function은 같은 값으로 계산됩니다. 같은 Q값을 만드는 V, A의 조합이 무한히 많다는 뜻입니다.

$$
Q(s,a)=(V(s)+c)+(A(s,a)-c)
$$

따라서 network를 통해 추정된 $V(s;\theta,\beta)$와 $A(s,a;\theta,\alpha)$가 각각 $V(s)$와 $A(s,a)$의 좋은 추정치인지 확신할 수 없습니다.

이 문제를 해결하기 위해 네트워크 상에서 Q의 정의를 살짝 바꿉니다. 

$$
Q(s, a; \theta, \alpha, \beta) = V(s; \theta, \beta) + \left[ A(s, a; \theta, \alpha) - \max_{a'} A(s, a'; \theta, \alpha) \right]
$$

위 식은 optimal action $a^*$를 선택했을 때 뒷 항(advantage값)이 0이 됩니다. $a^*$가 advantage를 최대화하는 행동이기 때문이죠. 즉 $a^*$를 선택했을 때 V stream은 정확히 optimal action의 Q값을 예측하게 됩니다.

물론 이론적인 정의에 따르면 V값은 모든 action에 대한 Q-value의 기댓값을 측정해야 합니다. 하지만 optimal policy 하에서 $V(s;\theta,\beta)=Q(s,a^∗)$ 라는 제약을 강제함으로써 V값이 unique하게 결정되고, V가 결정되면 A도 unique합니다. Q값 내부에서 V와 A가 역할을 명확히 나누어 가지는 거죠.

학습에 안정성을 부여하기 위해, 실제로는 다음과 같은 정의를 사용합니다.

$$
Q(s, a; \theta, \alpha, \beta) = V(s; \theta, \beta) + \left[ A(s, a; \theta, \alpha) - \frac{1}{|\mathcal{A}|} \sum_{a'} A(s, a'; \theta, \alpha) \right]
$$

아까는 A값의 최댓값을 빼주었는데, 이번에는 평균을 빼주는 방식입니다. max는 하나의 행동에 대한 값을 그대로 쓰기 때문에 학습 과정에서 어떤 행동의 advantage 값이 조금만 바뀌어도 max값이 바뀔 수 있습니다. 그러면 기준점이 갑자기 크게 흔들려서 다른 모든 advantage 값이 크게 조정되어야 합니다. 학습이 불안정해지는 거죠.

반면에 평균을 빼주면, 하나의 값이 바뀌었을 때 기준점이 더 부드럽게 변합니다. 모든 action값에 해당 변화량이 분산되니까요. 따라서 최적화가 더 안정적입니다.

예를 들어, action이 3개이고 advantage 값이 다음과 같다고 하겠습니다.

$$
A=[5.0,4.9,2.0]
$$

max 방식의 경우 다음과 같이 advantage가 계산됩니다.

$$
A−\text{max}\;A=[0,−0.1,−3.0]
$$

여기서 학습을 통해 a2의 advantage가 4.9에서 7.0으로 바뀌었다고 합시다.

$$
A=[5.0,7.0,2.0]
$$

이제 $\text{max}A$가 7.0으로 바뀌면서 최종 값은 다음과 같습니다.

$$
A−\text{max}\;A=[−2.0,0,−5.0]
$$

이때 mean 방식의 경우에는 처음

$$
A−\text{mean}\;A=[1.03,0.93,−1.97]
$$

에서 a2가 7.0으로 바뀌면서

$$
A−\text{mean}\;A=[0.33,2.33,-2.67]
$$

가 됩니다. max 방식보다 훨씬 변화량이 적은 것을 알 수 있습니다.


물론 mean으로 보정해주면 optimal action $a^*$를 넣었을 때 방금 정의했던 $V(s)$의 역할과도 조금 어긋납니다.

$$
Q(s,a)=V(s)+[\text{max}-\text{mean}]
$$

즉, V stream의 출력값이 진짜 $V(s)$의 역할과는 $\text{max}-\text{mean}$ 만큼 차이나서 identifiability가 완벽하지 않습니다. 그럼에도 모든 advantage값에서 같은 상수를 빼주는 것이나 마찬가지이므로 action들의 order에는 영향이 없습니다. Q값에서 중요한 것은 그 값 자체가 아니라 '어떤 action이 더 좋은 값을 가지고 있는지'였죠. 어차피 $\epsilon$-greedy 전략에는 영향이 없습니다.
