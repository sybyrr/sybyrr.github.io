---
title: Multi-view Pig Posture Recognition
linkTitle: Multi-view Pig Posture Recognition
summary: We trained a model that classifies pig postures in images from barn cameras it never saw during training. The Kaggle macro-F1 rose from 0.513 to 0.792.
description: The model classifies pig postures in images from cameras it never saw during training
weight: 5
kind: Team project
period: Mar. – Apr. 2026
hideMeta: true
tags: [Computer Vision, Domain Generalization, ConvNeXt V2]
---

**Team project** (3 people) · COSE471 Data Science, Korea University · Mar. – Apr. 2026

[Code](https://github.com/sybyrr/multiview-pig-posture) · [README](https://github.com/sybyrr/multiview-pig-posture/blob/main/README.en.md) · [Kaggle](https://www.kaggle.com/competitions/multi-view-pig-posture-recognition)

This project trains a model that classifies a pig's posture into five classes from barn camera images. The goal is for the model to work on images from cameras it never saw during training. Our team raised the Kaggle macro-F1 from 0.513 with the baseline to 0.792 with the final model.

## Problem

![Top row: training images. Bottom row: test images. From left to right: lateral left, lateral right, sitting, standing, sternal](postures.jpg)

*The top row shows training images, and the bottom row shows test images. From left to right, the pigs are lying on their left side, lying on their right side, sitting, standing, and lying on their chest (sternal).*

- **The training and test images come from different cameras.** Five cameras recorded the basic training set, and three others recorded the test set. Viewing angle and brightness vary by camera.
- **The validation score did not match the Kaggle score.** Our first baseline scored 0.926 on our validation set but only 0.513 on Kaggle. Kaggle accepted only two submissions per day, so we needed a validation score that we could use to compare models without submitting them.
- **The classes are imbalanced.** The basic training set has 680 sitting examples and 9,617 standing examples. Macro-F1 weights every class equally, so a model that fails on sitting loses a large part of the score.

## Approach

**We used separate cameras for validation.** For the first baseline, we split the pigs at random, so pigs from the same image ended up in both the training and validation sets. We then chose some of the cameras and used all of their images only for validation. The gap between the validation and Kaggle scores fell from 0.41 to 0.08.

**The model classifies the posture in three stages.** The first stage decides whether the pig is sitting, standing, or lying. The second stage decides whether a lying pig is on its chest or on its side, and the third stage decides between the left and right sides. All three stages share a ConvNeXt V2 Tiny backbone. If the first stage committed to a single posture, the later stages could not correct a wrong choice. We therefore multiply the probabilities of the stages and choose the posture with the highest result:

$$
P(\text{Lateral left}) = p_1(\text{Lying})\,p_2(\text{Lateral})\,p_3(\text{Left})
$$

**We swapped the left and right labels of flipped images.** If we flip an image of a pig lying on its left side, the pig in the new image is lying on its right side. We therefore swapped the two labels whenever we flipped an image.

**We combined five models.** We trained five models and used a different camera as the validation set for each one. The final prediction is the average of their probabilities. For each model, we also averaged the predictions on several slightly changed versions of the same image (test-time augmentation). Because the test images are generally brighter than the training images, we randomly increased the brightness of the training images.

## Results

| Model | Kaggle macro-F1 |
|---|:---:|
| Baseline (ConvNeXt, random split) | 0.513 |
| New baseline (camera split, 60 extra images, weighted sampling, flips) | 0.636 |
| ConvNeXt V2 + hierarchical head | 0.709 |
| + Test-time augmentation | 0.720 |
| + 5-fold ensemble | 0.780 |
| + Brightness augmentation (final) | **0.792** |

## Limitations

- **There are few sitting examples.** Sitting makes up only 3% of the basic training set. The validation F1 of the single hierarchical model on sitting is 0.21, the lowest of the five classes.
- **The validation score is not fully reliable.** The Kaggle scores of the five models ranged from 0.530 to 0.760, and we could not predict this difference from the validation scores.

*Example images: [Viewpoint-Aware Pig Posture Recognition Dataset](https://huggingface.co/datasets/anilbhujel/viewpoint-aware-pig-posture-recognition) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped around the pigs).*
