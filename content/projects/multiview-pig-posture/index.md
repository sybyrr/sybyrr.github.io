---
title: Multi-view Pig Posture Recognition
date: 2026-12-30
linkTitle: Multi-view Pig Posture Recognition
summary: We trained a model that classifies the posture of pigs in barn camera images. The goal is for the model to work on images from cameras it never saw during training.
description: The model classifies pig postures in images from cameras it never saw during training
weight: 5
kind: Team project
period: Mar. – Apr. 2026
hideMeta: true
tags: [Computer Vision, Domain Generalization, ConvNeXt V2]
---

**Team project** · Mar. – Apr. 2026
<small>COSE471 Data Science, Korea University</small>

[Code](https://github.com/sybyrr/multiview-pig-posture) | [README](https://github.com/sybyrr/multiview-pig-posture/blob/main/README.en.md) | [Kaggle](https://www.kaggle.com/competitions/multi-view-pig-posture-recognition)

The task is to classify a pig's posture into five classes from barn camera images. The training images and the test images come from different cameras, so the model has to work on viewing angles and brightness that it never saw during training. Our team raised the Kaggle macro-F1 from 0.513 with a ConvNeXt baseline to 0.792 with the final model.

![Top row: training images. Bottom row: test images. From left to right: lateral left, lateral right, sitting, standing, sternal](postures.jpg)

*The top row shows training images, and the bottom row shows test images. From left to right, the pigs are lying on their left side, lying on their right side, sitting, standing, and lying on their chest.*

## Approach

1. We used all images from some of the cameras only for validation. The gap between our validation score and the Kaggle score fell from 0.41 to 0.08, so we could compare models without submitting them.
2. The model classifies the posture in three stages. It first separates sitting, standing, and lying, then lying on the chest and lying on the side, and finally the left and right sides.
3. We trained five models, each with a different camera as the validation set, and averaged their predictions.

## Results

| Model | Kaggle macro-F1 |
|---|:---:|
| Baseline (ConvNeXt, random split) | 0.513 |
| New baseline (validation on separate cameras, 60 extra images, weighted sampling, flips) | 0.636 |
| Three-stage model (ConvNeXt V2) | 0.709 |
| **Final model** (five models, averaged predictions, brightness augmentation) | **0.792** |

*Example images: [Viewpoint-Aware Pig Posture Recognition Dataset](https://huggingface.co/datasets/anilbhujel/viewpoint-aware-pig-posture-recognition) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped around the pigs).*
