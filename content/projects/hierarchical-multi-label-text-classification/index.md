---
title: Hierarchical Multi-Label Text Classification without Labels
linkTitle: Hierarchical Text Classification without Labels
summary: I classified Amazon product reviews into 531 classes without any labeled reviews. The Kaggle private score rose from 0.360 to 0.745.
description: The model classifies Amazon product reviews into 531 classes without any labeled reviews
weight: 3
kind: Individual project
period: Nov. – Dec. 2025, Nov. – Dec. 2026
hideMeta: true
tags: [NLP, Weak Supervision, Text Classification]
---

**Individual project** · DATA304 Big Data Analysis, Korea University · Nov. – Dec. 2025, rebuilt Nov. – Dec. 2026

[Code](https://github.com/sybyrr/hierarchical-multi-label-text-classification) · [README](https://github.com/sybyrr/hierarchical-multi-label-text-classification/blob/main/README.en.md) · [Kaggle](https://www.kaggle.com/competitions/big-data-analysis-final-project)

This project classifies Amazon product reviews into 531 classes without any ground-truth labels. I first worked on it as the final project of a course. After the deadline, I rebuilt the whole pipeline from scratch, and the Kaggle private score (Samples F1) rose from 0.360 to 0.745. The first-place score on the leaderboard at the course deadline was 0.733.

## Problem

![A review is matched to a path in the class taxonomy](task.png)

The classes form a taxonomy that is mostly three levels deep, and each review has two or three classes along one path. The course provided only the reviews, the class names, the taxonomy, and ten keywords per class.

- **There are no labels and no validation set.** I had to create the training labels first, and there was no data to check how accurate those labels were.
- **The review text does not always tell the answer.** The true classes are Amazon's own product categories, not labels that someone assigned after reading the reviews. For example, 17% of the test reviews labeled `cats` mention only dogs, not cats.
- **A model learns the errors in its training labels.** Labels created by a model contain errors, and another model trained on those labels learns the errors too.

## Approach

The pipeline creates labels, corrects them, and then trains a classifier on them.

![The four steps of the pipeline with the Kaggle public score after each step](method.png)

1. **A pretrained NLI model creates the initial labels.** NLI (Natural Language Inference) is the task of deciding whether one sentence is true given another sentence. DeBERTa, a model trained for this task, reads a review and a sentence such as "this product is about dogs, specifically food." and returns a probability for each class. I multiply the probabilities of the classes on each path and use the path with the largest product as the label.
2. **Class embeddings correct the labels.** The model in step 1 sees only the names of a class and its parent. In this step, I collect more text about each class: its name and keywords, the reviews assigned to it in step 1, and example reviews written by GPT-4o mini. I average the E5 embeddings of these texts and change the label of each review to the path with the most similar embeddings.
3. **Models trained on one set of reviews label the other set.** An E5 model trained on the test reviews predicts the labels of the train reviews. A new E5 model trained on those labels then predicts the labels of the test reviews. I repeat this process twice. Each model predicts labels only for reviews that it was not trained on, so it does not simply repeat the labels it has learned.
4. **A single BERT model makes the final prediction.** I train the model on the train and test reviews with the labels from step 3. The course allowed us to use the unlabeled test reviews for training.

## Results

| Model | Kaggle public | Kaggle private |
|---|:---:|:---:|
| Submitted at the course deadline | 0.366 | 0.360 |
| First place at the course deadline | 0.736 | 0.733 |
| Rebuilt, step 1 | 0.604 | 0.615 |
| Rebuilt, step 2 | 0.706 | 0.708 |
| Rebuilt, step 3 | 0.743 | 0.744 |
| **Rebuilt, final** | **0.745** | **0.745** |

I submitted the final model after the deadline, so it does not appear in the official ranking.

## Limitations

- **Accuracy of the created labels:** The same classifier trained on the ground-truth labels reaches 0.887, which is 0.142 higher than the score of the final model.
- **Rare classes:** The model finds almost none of the 50 lowest-level classes that received no reviews in step 2.
- **Performance on new reviews:** I also trained the final model on the unlabeled test reviews, so its score may be lower on reviews it has not seen. A model trained only on the train reviews scores 0.729.
- **Choice of the configuration:** Because there was no validation set, I chose the model configuration by looking at the Kaggle public score.
