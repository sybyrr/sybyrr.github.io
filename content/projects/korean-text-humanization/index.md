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

**Team project** · AIKU, Korea University · Jul. – Sep. 2026 · 2nd prize, AIKU Summer 2026 Projects

[Code](https://github.com/sybyrr/korean-text-humanization) · [README](https://github.com/sybyrr/korean-text-humanization/blob/main/README.en.md)

This project develops a small generator that takes Korean text written by an AI and rewrites it to read like human writing while keeping its content. We built on a method called [MASH](https://arxiv.org/abs/2601.08564) and applied it to Korean data with KoBART. We tested the generator on 2,044 news articles. The detector that we used in training classified 79.6% of the outputs as human-written, and a separate detector classified 71.3% of them as human-written. The semantic similarity between the input and the output was 0.988.

## Problem

It is expensive to have people rewrite a large number of AI texts by hand, so we needed another way to build training data. We also needed a way to measure whether a text reads like human writing. We used the judgments of a trained detector as a substitute for this measure. We then tested whether the generator also works on other domains and against a stronger detector, and whether people judge its outputs to be human-written.

## Approach

1. **We built the training pairs from human text.** Qwen3-8B and EXAONE-3.5-7.8B rewrote human-written articles, so each AI text already had a matching human original. After we filtered the pairs, 20,343 news pairs remained.
2. **We trained a detector.** We trained KLUE-RoBERTa to classify a text as human-written or AI-written, and kept only the pairs in which the detector classified both texts correctly.
3. **We trained the generator with style vectors (SFT).** We attach either an AI style vector or a human style vector to the encoder output of KoBART. With the AI style vector, the model learns to reconstruct the AI text. With the human style vector, the model learns to produce the human original.
4. **We trained the generator further with DPOP.** DPOP is a training method that compares a preferred text with a rejected text. We used the human original as the preferred text and an SFT output that the detector classified as AI-written as the rejected text. This step uses only the detector's output scores, so it does not need the detector's parameters or gradients.

## Results

ASR (attack success rate) is the share of outputs that a detector classifies as human-written. SCRN is a separate detector that was not used to train the generator.

| Model | RoBERTa ASR ↑ | SCRN ASR ↑ | Semantic cosine ↑ | Collapse rate ↓ |
|---|:---:|:---:|:---:|:---:|
| SFT | 72.8% | 63.3% | 0.988 | 0.3% |
| **SFT + DPOP** | **79.6%** | **71.3%** | **0.988** | 0.8% |

We also compared the generator with a prompting baseline on 100 news articles. The baseline asks the LLM that wrote each text to rewrite it in a human style. Both detectors classified all of the baseline's outputs as AI-written.

![t-SNE of detector features: rewritten texts overlap with human originals, and AI texts form a separate cluster](news_tsne.png)

*This plot shows the detector's internal features for 200 news articles. The rewritten texts (SFT, DPO) overlap with the human originals, and the AI texts (x_ai) form a separate cluster.*

**Other domains.** We trained one generator for each of six domains and tested every generator on all six domains. The average RoBERTa ASR was 53.7% when the training and test domains were the same, and 15.2% when they were different.

![Attack success rate for every pair of training and test domains](cross_domain_heatmap.png)

**A stronger detector.** We trained a new detector on the generator's outputs, and this detector classified almost all of them as AI-written (ASR 3.38%). We then trained the generator further against the new detector, but the ASR rose only to 3.93%.

**Human raters.** Four raters judged 50 articles in four versions. They judged 70% of the human originals and 68% of the original AI texts to be human-written. For the outputs of the first generator and the further-trained generator, the shares were 64% and 58%. We have only 50 judgments per version, so these differences are hard to interpret.

![Share of texts that raters judged to be human-written, by version](human_evaluation_results.png)

## Limitations

- In our evaluation, people did not judge the rewritten texts to be human-written more often than the original AI texts.
- The generator is much less effective on domains that it was not trained on.
- Under some settings, the generator repeated the same phrases more often. A high ASR and a high semantic similarity do not guarantee that a text is natural or factually accurate.
