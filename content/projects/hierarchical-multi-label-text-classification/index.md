---
title: Hierarchical Multi-Label Text Classification without Labels
date: 2026-12-30
linkTitle: Hierarchical Text Classification without Labels
summary: I classified Amazon product reviews into 531 classes without any labeled reviews. After the course ended, I rebuilt the pipeline, and its score passed the first-place score at the course deadline.
description: The model classifies Amazon product reviews into 531 classes without any labeled reviews
weight: 3
kind: Individual project
period: Nov. – Dec. 2025, Nov. – Dec. 2026
hideMeta: true
tags: [NLP, Weak Supervision, Text Classification]
---

**Individual project** · Nov. – Dec. 2025, Nov. – Dec. 2026
<small>DATA304 Big Data Analysis, Korea University</small>

[Code](https://github.com/sybyrr/hierarchical-multi-label-text-classification) | [README](https://github.com/sybyrr/hierarchical-multi-label-text-classification/blob/main/README.en.md) | [Kaggle](https://www.kaggle.com/competitions/big-data-analysis-final-project)

The task is to classify Amazon product reviews into 531 classes without any labeled reviews. The course provided only the reviews, the class names, the class taxonomy, and ten keywords per class. After the course ended, I rebuilt the whole pipeline from scratch, and the Kaggle private score (Samples F1) rose from 0.360 to 0.745. The first-place score at the course deadline was 0.733.

![A review is matched to a path in the class taxonomy](task.png)

## Approach

1. A pretrained NLI model reads each review and chooses the classes that match it best. These classes become the initial labels.
2. An embedding model converts each review and the text collected for each class (its name, keywords, and example reviews) into vectors. The label of each review is then changed to the classes with the most similar vectors.
3. The reviews are divided into two sets. A model trained on one set predicts new labels for the other set, and then the two sets switch roles. Because no model labels the reviews it was trained on, the errors in the labels are less likely to be repeated.
4. A single BERT classifier is trained on the improved labels and makes the final predictions.

## Results

| Model | Kaggle private score |
|---|:---:|
| My submission at the course deadline | 0.360 |
| First place at the course deadline | 0.733 |
| **Rebuilt pipeline** | **0.745** |

I submitted the rebuilt model after the deadline, so it does not appear in the official ranking.
