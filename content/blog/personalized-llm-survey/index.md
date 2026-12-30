---
title: "[논문 리뷰] Personalized LLM : Survey"
date: 2026-07-01T15:44:39+09:00
categories: ["논문 리뷰"]
tags: []
summary: "앞으로의 갈피를 잡아줄 survey 논문. LLM Agent가 user와 agent의 장기적인 상호작용을 지원하게 되면서 personalization이 핵심적인 능력으로 부상했습니다. Personalization은 간단히 말하자면 같은 질문이라도 user의 domain, 관심사 등에…"
canonicalURL: "https://velog.io/@sybyrr/논문-리뷰-Personalized-LLM-Survey"
---

####  [Toward Personalized LLM-Powered Agents: Foundations, Evaluation, and Future Directions (ACM Computing Surveys, 2026)](https://arxiv.org/abs/2602.22680)

앞으로의 갈피를 잡아줄 survey 논문. LLM Agent가 user와 agent의 장기적인 상호작용을 지원하게 되면서 personalization이 핵심적인 능력으로 부상했습니다. Personalization은 간단히 말하자면 같은 질문이라도 user의 domain, 관심사 등에 따라서 다른 답변을 내뱉도록 하는 것입니다. 

Personalized agent는 단순히 답변 스타일을 user에게 맞추는 것이 아니라, user의 의도를 추론하고, 그 의도를 시간이 지나면서 유지하거나 업데이트하고, personalized plan을 생성하고, 그걸 실제로 적용하는 등의 과정을 모두 포함하며, 그 과정이 내부적으로 계속해서 반복되는 closed-loop 형태입니다. 하지만 user의 변하는 선호와 다양한 형태로 들어오는 multimodal feedback, planning/execution/memory 등 component들의 consistency, 개인화와 일반적인 작업 수행 능력의 균형, privacy 등 고려해야 할 점이 많아 아직은 미성숙한 분야입니다.

처음에 personalization이 preference optimization과 무엇이 다른지 의문을 가졌었는데, 후자는 generic한 사람의 선호를 반영하는 것이고, 전자는 특정 사람의 선호를 반영하는 것입니다. 따라서 reward가 사용자별로 다르고, 서로 모순될 수도 있습니다. 또 personalization은 user와 상호작용하면서 계속해서 진화할 수 있습니다.  

LLM Agent에서 personalization을 적용 가능한 부분은 크게 Profile Modeling, Memory, Planning, Action Execution이 있습니다. 개인적으로 그 중에서 Memory에 관심을 가지게 되었는데, 이미 관심을 가지고 있던 recsys, retrieval과 연관이 있었기 때문입니다. 따라서 앞으로도 그에 대한 논문을 살펴볼 예정입니다. 

![](01.png)

Memory는 크게 사용자의 input과 상호작용 이력을 저장하는 personal memory, 추론 과정이나 작업물을 저장하는 system memory로 구분할 수 있습니다. System memory는 보통 작업 자체를 수행할 때 필요한 것이므로 여기서는 personal memory에 집중합니다. Personal memory는 LLM 내부에 저장하는지, 외부에 저장하는지에 따라 internal memory와 external memory로 구분됩니다. Internal memory는 update할 때마다 retrain해야 하는 등의 문제가 있으니 external memory에 집중합니다. External memory는 temporal scale에 따라 long-term과 short-term으로 구분되는데, short-term은 최근 대화 context를 유지해 immediate response가 가능하지만 context window의 제약에 걸리고, long-term은 session을 넘나드는 user information을 저장함으로써 지속적인 adaptation이 가능하지만 정보 과부하와 stale content에 취약합니다. 보통은 hybrid 구조를 사용합니다. 

Memory를 통한 개인화는 user-relevant information을 저장하고, 시간에 따라 update하며, 필요할 때 retrieve함으로써 작동합니다. 즉 3가지 부분에서 모두 개인화가 들어갈 수 있습니다.

정보를 저장할 때는 text 형태로 저장하는지, tree/vector/graph 등의 구조화된 형태로 저장하는지에 따라 갈립니다. update할 때는 새 정보와의 similarity를 기반으로 이전 정보를 고치거나, implict한 변화를 잡기 위해 LLM의 추론 능력을 활용하여 이전 정보와 consistency를 유지할 수 있습니다. 검색할 때는 역시 구조화된 형태를 활용하거나, 유사도 기반으로 검색하거나, 학습된 policy를 활용해 통제할 수 있습니다. 

중요한 점은 모두 similarity 등 수동적인 절차에서 능동적인 component로 바뀌고 있다는 점입니다. 또 올바른 정보를 저장하는 것뿐 아니라 실제 사용자의 선호에 도움이 되는 정보를 저장, update, retrieve해야 한다는 점이 핵심입니다. 

특히 update 당시에는 중요한 정보를 잃지 않으면서, 정해진 budget 안에서 transient/durable 정보를 구분해야 합니다.
