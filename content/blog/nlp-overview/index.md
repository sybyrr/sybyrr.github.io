---
title: "[LLM] NLP overview"
date: 2026-01-16T16:03:17+09:00
categories: ["LLM"]
tags: []
summary: "방학 중 진행하는 프로젝트 및 해커톤 주제가 모두 LLM에 관련되어 있어서 LLM 개념을 조금 더 심층적으로 공부해보려고 합니다. 안타깝게도 CME295에는 실습 코드가 없습니다. 학기 중에는 CS336을 따라가며 모델 구현도 더 연습해보고 싶네요. NLP(Natural…"
canonicalURL: "https://velog.io/@sybyrr/LLM-NLP-overview"
---

방학 중 진행하는 프로젝트 및 해커톤 주제가 모두 LLM에 관련되어 있어서 LLM 개념을 조금 더 심층적으로 공부해보려고 합니다. 안타깝게도 CME295에는 실습 코드가 없습니다. 학기 중에는 CS336을 따라가며 모델 구현도 더 연습해보고 싶네요.

> 해당 포스트는 고려대학교 이상민 교수님의 CS474 딥러닝 수업 및 Stanford CME295를 기반으로 작성되었습니다.

### NLP overview

NLP(Natural Language Processing)는 사람의 언어를 컴퓨터가 이해하고 처리하도록 하는 과정입니다. 

일반적으로, 자연어를 컴퓨터가 직접 이해하기는 불가능하겠죠. 그래서 언어를 **벡터 공간에 매핑**하는 것이 필수적입니다. 

일반적으로 단어를 벡터 공간에 매핑하기 위해서는 전처리 및 Tokenization 과정이 필수적이지만, 여기서는 넘어가고 바로 Word Representation부터 보겠습니다.

#### Word Representation

단어를 vector로 나타내는 방법은 여러 가지가 있습니다. 가장 먼저 생각할 수 있는 방식은 바로 One-Hot Encoding입니다. 
이건 단순히 모든 단어를 binary vector로 만드는 것입니다. 어떤 단어에 correspond하는 위치에서, 해당 단어가 맞으면 1, 아니면 0을 반환합니다. 아래 그림이 가장 직관적이네요.

<p align="center">
  <img src="01.png" width="500">
</p>

그런데 이렇게 나타내면 문서에 포함된 단어가 많아질수록 벡터의 크기가 계속 커질 수밖에 없습니다. 그래서 문서의 문장들로부터 학습하는 dense vector을 만들게 됐습니다. 대표적인 것이 바로 Word2Vec이죠. 


#### RNNs

그런데 이렇게 word representation으로 언어를 표현하는 데에는 한계가 있었습니다. 바로 토큰이 **어디 있느냐에 상관 없이** 표현한다는 것인데요, 결론적으로는 **문장**을 다룰 방법이 필요했고, 그래서 sequential data를 처리 가능한 RNN 모델이 쓰이게 됩니다.

![](02.png)

RNN은 현재 단어뿐 아니라 이전 state의 정보까지 활용해서 다음 단어를 예측하는 모델입니다. 하지만 RNN은 이전 state의 정보를 hidden state에 몰아서 저장하다 보니, 오래된 정보는 쉽게 잊는다는 문제점이 있었어요.

![](03.png)

그래서 LSTM이라는 모델이 등장하게 됩니다. LSTM은 gate unit을 활용해 오래된 정보 중에서 중요한 것들을 더 잘 기억하게 됩니다. 

#### Attention

그리고 과거로부터 더 직접적인 연결을 얻기 위해서 그 유명한 attention이라는 개념이 등장했습니다. 

처음 attention이 등장한 것은 번역 task를 수행하기 위해서였습니다. 한국어를 영어로 번역할 때를 생각해 보면 어순을 고려해야 하죠. 언어별로 문장 구조가 다르니까요. 그렇다면 모델이 번역 task를 수행할 때도 '이 자리에 원문의 어떤 단어를 predict해야 하는가'를 알려줄 수 있다면 훨씬 나은 성능을 보이지 않을까요? 결국은 long-term dependency 문제들을 해결하기 위해서 등장한 개념입니다.

![](04.png)

이 attention이라는 개념이 바로 Transformer 논문(Attention is all you need)의 핵심이었죠. 간단하게 말하자면, 문장을 sequential하게 처리하는 대신 model이 문장의 다른 모든 단어들에 대해 직접적인 연결을 가지게 하는 겁니다. 

![](05.png)

이미 학교 수업 때 다룬 내용이라 여기서는 high-level의 플로우만 짚고, 나중에 기회가 된다면 NLP 시리즈에서 word representation, RNN, Attention 등에 대해 더 자세히 설명해보겠습니다.
