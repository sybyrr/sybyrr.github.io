---
title: Dexterous Hand-Object Manipulation with Reinforcement Learning
linkTitle: Dexterous Hand-Object Manipulation with RL
summary: I trained PPO policies that let a robot hand grasp and move objects by following recorded human motion. All three motions use the same configuration.
description: A robot hand follows recorded human motion in Isaac Lab
weight: 2
kind: Individual project
period: May – Jun. 2026
hideMeta: true
tags: [Reinforcement Learning, PPO, Isaac Lab]
---

**Individual project** | DATA403 Reinforcement Learning, Korea University | May – Jun. 2026

[Code](https://github.com/sybyrr/dexterous-hand-object-rl) | [README](https://github.com/sybyrr/dexterous-hand-object-rl/blob/main/README.en.md)

A robot hand (Shadow Hand) has to grasp and move an object by following a recorded human motion. I trained one PPO policy in Isaac Lab for each of three motions, and all three policies use the same reward, network, and hyperparameters. The main difficulty was that a policy could earn much of the reward by imitating the hand motion without grasping the object. With the final reward, the policies carried the objects with a mean position error of 0.53 to 0.65 cm.

{{< gallery >}}
seq1.webp | Motion 1
seq2.webp | Motion 2
seq3.webp | Motion 3
{{< /gallery >}}

## Approach

1. I added a reward for the position of each fingertip relative to the object. This reward drops if the hand moves on and leaves the object behind.
2. I added a reward that the policy receives when the thumb and another finger hold the object from opposite sides.
3. Early in training, an assist force pulls the object toward the recorded motion. The force is gradually reduced and is completely off for the last 6,000 of 10,000 epochs.

## Results

| Mean error from the recorded motion | Motion 1 | Motion 2 | Motion 3 |
|---|:---:|:---:|:---:|
| Object position | **0.54 cm** | **0.65 cm** | **0.53 cm** |
| Hand keypoints | 2.73 cm | 2.88 cm | 2.14 cm |

I measured these results without the assist force. In motion 3, the policy lifts and carries the object but does not reproduce its forward flip.

*Motion data: [HO-Cap](https://irvlutd.github.io/HOCap/) (CC BY 4.0). The course provided the base environment.*
