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

**Individual project** · DATA403 Reinforcement Learning, Korea University · May – Jun. 2026

[Code](https://github.com/sybyrr/dexterous-hand-object-rl) · [README](https://github.com/sybyrr/dexterous-hand-object-rl/blob/main/README.en.md)

This project trains PPO policies for a robot hand (Shadow Hand) in Isaac Lab. The robot hand has to grasp and move an object by following a recorded human motion (the reference) from the HO-Cap dataset. There are three motions, and I trained a separate policy for each one. The reward, network, and hyperparameters are identical for all three policies.

{{< gallery >}}
seq1.webp | Motion 1
seq2.webp | Motion 2
seq3.webp | Motion 3
{{< /gallery >}}

## Problem

- **The reference is not physically valid.** In parts of the recording, the fingers are inside the object or hover without touching it, so a policy that copies the reference rarely moves the object.
- **The policy can earn reward without the object.** A policy that only imitates the hand motion already receives much of the reward, so it follows the motion without grasping the object.
- **One configuration has to work for all three motions.** A change that improved one motion often made another motion fail.

## Approach

The reward is the sum of six terms minus a penalty:

$$
r = 2.0\,r_{obj} + 2.0\,r_{hand} + 1.0\,r_{tip} + 1.0\,r_{fc} + 0.5\,r_{contact} + 0.3\,r_{pose} - p
$$

| Term | What it does |
|---|---|
| $r_{obj}$ | Matches the object's position and rotation to the reference |
| $r_{hand}$ | Matches 21 hand keypoints to the reference |
| $r_{tip}$ | Matches each fingertip's position relative to the object to the reference |
| $r_{fc}$ | Makes the thumb and another finger hold the object from opposite sides |
| $r_{contact}$ | Keeps the fingertips in contact with the object while the object is being moved |
| $r_{pose}$ | Makes the robot's finger joints weakly follow the human finger motion |
| $p$ | Discourages large actions and fast joint motion |

Two of these terms prevent the policy from following the motion without grasping the object. The first is the fingertip term $r_{tip}$. It measures where each fingertip is relative to the object, so the reward drops if the hand moves on and leaves the object behind:

$$
r_{tip} = \frac{1}{5}\sum_f e^{-20 d_f}
$$

The second is the force-closure term $r_{fc}$. It is active only while the reference hand is closing in on the object. The policy receives this reward when the thumb and another finger touch the object from opposite sides, as the human hand does in the reference:

$$
r_{fc} = g_{close}\,\max_j\, o_j \sqrt{c_{thumb}\,c_j}
$$

In these formulas, $d_f$ is the position error of fingertip $f$, and $c$ is the contact level of a fingertip from 0 to 1. $o_j$ measures how closely the distance between the thumb and finger $j$ matches the reference, and $g_{close}$ turns the term on and off.

I also used three techniques during training:

- **Reference state initialization:** Episodes start at random frames of the reference, so the policy also practices the later parts of the motion from the beginning of training.
- **Virtual object controller:** An assist force pulls the object toward the reference early in training. The force is gradually reduced and is completely off from epoch 4,000 of 10,000.
- **Early termination:** An episode ends when the object is more than 40 cm from the reference or spins abnormally fast.

## Results

I measured all results from the first frame of each motion, without the assist force.

| Mean error from the reference | Motion 1 | Motion 2 | Motion 3 |
|---|:---:|:---:|:---:|
| Object position | **0.54 cm** | **0.65 cm** | **0.53 cm** |
| Hand keypoints | 2.73 cm | 2.88 cm | 2.14 cm |

The videos below show the target motions. The top half is the original video of a person, and the bottom half shows the same motion on the Shadow Hand.

{{< gallery >}}
seq1_target.webp | Target of motion 1
seq2_target.webp | Target of motion 2
seq3_target.webp | Target of motion 3
{{< /gallery >}}

## Limitations

- **Rotation in motion 3:** The policy lifts and carries the object but does not reproduce the forward flip (mean rotation error 98°).
- **Difference between seeds in motion 3:** I trained two policies with the same configuration and different seeds, and only one of them lifted the object.
- **Grasp in motion 2:** The policy holds the object mainly with the thumb and middle finger. In the target video, four fingers wrap around the object.

*Data and human videos: [HO-Cap](https://irvlutd.github.io/HOCap/) (CC BY 4.0, videos cropped). The course provided the base environment and the target videos.*
