---
title: Humanizing LLM-Generated Korean Text
date: 2026-12-30
linkTitle: Humanizing LLM-Generated Korean Text
summary: We trained a small language model that rewrites AI-generated Korean text in a more human-like style. The project won 2nd prize in the AIKU Summer 2026 Projects.
description: A 124M-parameter model rewrites AI-written Korean text to read like human writing
weight: 4
kind: Team project
period: Jul. – Sep. 2026
hideMeta: true
tags: [NLP, Preference Optimization, KoBART]
---

**Team project** · Jul. – Sep. 2026
<small>AIKU, Korea University</small>

[Code](https://github.com/sybyrr/korean-text-humanization) | [README](https://github.com/sybyrr/korean-text-humanization/blob/main/README.en.md)

We trained a small generator (124M parameters) that takes Korean text written by an AI and rewrites it to read like human writing while keeping its content. We built on a method called [MASH](https://arxiv.org/abs/2601.08564) and applied it to Korean data with KoBART. We tested the generator on 2,044 news articles. KLUE-RoBERTa, the detector that we used in training, classified 79.6% of the rewritten articles as human-written. SCRN, a detector that we did not use in training, classified 71.3% of them as human-written. The project won 2nd prize in the AIKU Summer 2026 Projects.

![t-SNE of detector features: rewritten texts overlap with human-written articles, and AI-written articles form a separate cluster](news_tsne.png)

*This plot shows the internal features of KLUE-RoBERTa for 200 news articles. The rewritten texts (SFT, DPO) overlap with the human-written articles, and the AI-written articles (x_ai) form a separate cluster.*

## Approach

1. Two LLMs rewrote human-written articles, which gave us 20,343 pairs of a human-written article and its AI-written version.
2. We trained KoBART on these pairs to turn the AI-written version back into the human-written article (SFT).
3. We trained the generator further to prefer the human-written article over its own outputs that KLUE-RoBERTa classified as AI-written (DPOP).

## Results

| Model | KLUE-RoBERTa (used in training) | SCRN (not used in training) | Semantic similarity |
|---|:---:|:---:|:---:|
| SFT | 72.8% | 63.3% | 0.988 |
| **SFT + DPOP** | **79.6%** | **71.3%** | **0.988** |

The two detector columns show the share of rewritten articles that each detector classified as human-written.
