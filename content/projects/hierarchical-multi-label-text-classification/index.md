---
title: Hierarchical Multi-Label Text Classification without Labels
linkTitle: Hierarchical Text Classification without Labels
summary: I classified Amazon product reviews into 531 classes without any labeled reviews. After the course ended, I rebuilt the pipeline, and its score passed the first-place score at the course deadline.
description: The model classifies Amazon product reviews into 531 classes without any labeled reviews
weight: 3
kind: Individual project
period: Nov. – Dec. 2025, Nov. – Dec. 2026
hideMeta: true
tags: [NLP, Weak Supervision, Text Classification]
---

**Individual project** | DATA304 Big Data Analysis, Korea University | Nov. – Dec. 2025, rebuilt Nov. – Dec. 2026

[Code](https://github.com/sybyrr/hierarchical-multi-label-text-classification) | [README](https://github.com/sybyrr/hierarchical-multi-label-text-classification/blob/main/README.en.md) | [Kaggle](https://www.kaggle.com/competitions/big-data-analysis-final-project)

The task is to classify Amazon product reviews into 531 classes without any labeled reviews. The course provided only the reviews, the class names, the class taxonomy, and ten keywords per class. After the course ended, I rebuilt the whole pipeline from scratch, and the Kaggle private score (Samples F1) rose from 0.360 to 0.745. The first-place score at the course deadline was 0.733.

![A review is matched to a path in the class taxonomy](task.png)

## Approach

1. A pretrained NLI model reads each review and creates the initial labels.
2. I compare the embedding of each review with the embeddings of the classes and correct the labels.
3. A model trained on one set of reviews labels the other set. Each model labels only reviews that it was not trained on, so it does not simply repeat the errors it has learned.
4. I train a single BERT classifier on the corrected labels.

## Results

| Model | Kaggle private score |
|---|:---:|
| My submission at the course deadline | 0.360 |
| First place at the course deadline | 0.733 |
| **Rebuilt pipeline** | **0.745** |

I submitted the rebuilt model after the deadline, so it does not appear in the official ranking.
