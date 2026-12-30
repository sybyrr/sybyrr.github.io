---
title: Dexterous Hand-Object Manipulation with Reinforcement Learning
date: 2026-12-30
linkTitle: Dexterous Hand-Object Manipulation with RL
summary: I trained PPO policies that let a robot hand grasp and move objects by following recorded human motion.
description: A robot hand follows recorded human motion in Isaac Lab
weight: 2
kind: Individual project
period: May – Jun. 2026
hideMeta: true
tags: [Reinforcement Learning, PPO, Isaac Lab]
---

**Individual project** · May – Jun. 2026
<small>DATA403 Reinforcement Learning, Korea University</small>

[Code](https://github.com/sybyrr/dexterous-hand-object-rl) | [README](https://github.com/sybyrr/dexterous-hand-object-rl/blob/main/README.en.md)

A robot hand (Shadow Hand) has to grasp and move an object by following a recorded human motion. The course provided three motion sequences, and I trained a separate PPO policy for each sequence in Isaac Lab. The main difficulty was that all three policies had to be trained with one configuration, which means the same reward, network, and hyperparameters. A change that improved one sequence often made another sequence fail. With the final configuration, the policies carried the objects with a mean position error of 0.53 to 0.65 cm.

**Reference videos.** The top half shows the recorded human motion, and the bottom half shows the same motion on the Shadow Hand.

{{< gallery >}}
seq1_target.webp | Reference for sequence 1
seq2_target.webp | Reference for sequence 2
seq3_target.webp | Reference for sequence 3
{{< /gallery >}}

**Trained policies.** These videos show the policies that I trained to follow the references.

{{< gallery >}}
seq1.webp | Trained policy on sequence 1
seq2.webp | Trained policy on sequence 2
seq3.webp | Trained policy on sequence 3
{{< /gallery >}}

## Approach

1. I extended the observation with the position of each fingertip relative to the object. The policy can then tell where its fingers are on the object even when the object moves or rotates.
2. I added a reward that the policy receives when the thumb and another finger hold the object from opposite sides. This reward keeps the policy from following the hand motion without grasping the object.
3. Early in training, an assist force pulls the object toward the reference. The force is gradually reduced and is completely off for the last 6,000 of 10,000 epochs.

## Results

| Mean error from the reference | Sequence 1 | Sequence 2 | Sequence 3 |
|---|:---:|:---:|:---:|
| Object position | **0.54 cm** | **0.65 cm** | **0.53 cm** |
| Hand keypoints | 2.73 cm | 2.88 cm | 2.14 cm |

I measured these results without the assist force.

*Data and human videos: [HO-Cap](https://irvlutd.github.io/HOCap/) (CC BY 4.0, videos cropped). The course provided the base environment and the reference videos.*
