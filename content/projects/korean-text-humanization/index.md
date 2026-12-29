---
title: Humanizing LLM-Generated Korean Text
linkTitle: Humanizing LLM-Generated Korean Text
summary: We trained a small model that rewrites AI-written Korean text to read like human writing. Two detectors classified 79.6% and 71.3% of the rewritten news articles as human-written.
description: A 124M-parameter model rewrites AI-written Korean text to read like human writing
weight: 4
kind: Team project
period: Jul. – Sep. 2026
hideMeta: true
tags: [NLP, Preference Optimization, KoBART]
---

**Team project** | AIKU, Korea University | Jul. – Sep. 2026 | 2nd prize, AIKU Summer 2026 Projects

[Code](https://github.com/sybyrr/korean-text-humanization) | [README](https://github.com/sybyrr/korean-text-humanization/blob/main/README.en.md)

We trained a small generator (124M parameters) that takes Korean text written by an AI and rewrites it to read like human writing while keeping its content. We built on a method called [MASH](https://arxiv.org/abs/2601.08564) and applied it to Korean data with KoBART. We tested the generator on 2,044 news articles. The detector that we used in training classified 79.6% of the rewritten articles as human-written, and a detector that we did not use in training classified 71.3% of them as human-written.

![t-SNE of detector features: rewritten texts overlap with human originals, and AI texts form a separate cluster](news_tsne.png)

*This plot shows the detector's internal features for 200 news articles. The rewritten texts (SFT, DPO) overlap with the human originals, and the AI texts (x_ai) form a separate cluster.*

## Approach

1. Two LLMs rewrote human-written articles, which gave us 20,343 pairs of an AI text and its human original.
2. We trained KoBART on these pairs to turn an AI text into the human original (SFT).
3. We trained the generator further to prefer the human original over its own outputs that the detector classified as AI-written (DPOP).

## Results

| Model | Detector used in training | Detector not used in training | Semantic similarity |
|---|:---:|:---:|:---:|
| SFT | 72.8% | 63.3% | 0.988 |
| **SFT + DPOP** | **79.6%** | **71.3%** | **0.988** |

The two detector columns show the share of rewritten articles that each detector classified as human-written. In a small test with four raters, people did not judge the rewritten texts to be human-written more often than the original AI texts.
