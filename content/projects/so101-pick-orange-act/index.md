---
title: Robot Pick-and-Place with Imitation Learning in Simulation
date: 2026-12-30
linkTitle: Robot Pick-and-Place with Imitation Learning in Simulation
summary: In simulation, we trained policies that move three oranges onto a plate with an SO-101 robot arm. The project won 2nd place at the Fall 2026 AIKU Conference.
description: An SO-101 robot arm moves three oranges onto a plate in Isaac Sim
weight: 1
kind: Team project
period: Sep. – Dec. 2026
hideMeta: true
tags: [Imitation Learning, ACT, Isaac Sim, LeRobot]
---

**Team project** · Sep. – Dec. 2026
<small>AIKU × HandS, Korea University</small>

[Code](https://github.com/sybyrr/so101-pick-orange-act) | [README](https://github.com/sybyrr/so101-pick-orange-act/blob/main/README.en.md)

An SO-101 robot arm has to move three oranges onto a plate using only two camera images and its joint angles. We trained ACT policies in Isaac Sim, starting from 100 public human demonstrations. The policy trained only on these demonstrations often missed an orange and then got stuck until time ran out. We reduced the number of missed oranges and taught the robot to recover from the remaining misses, and the success rate rose from 62.0% to 94.3%. The project won 2nd place at the Fall 2026 AIKU Conference.

{{< gallery >}}
baseline.webp | The baseline misses an orange and gets stuck until time runs out
teacher.webp | The arm gets stuck, then the Teacher's second policy takes over and succeeds
student.webp | The Student, a single policy, moves all three oranges
{{< /gallery >}}

## Approach

1. We ran the policy in simulation, corrected its motion when it made a mistake, and added the corrected motions to the training data.
2. We trained the policy without dropout, because dropout caused a systematic error in the position of the gripper.
3. We trained a second policy that takes over when the arm gets stuck. We call the two policies together the *Teacher*.
4. We trained a single policy, the *Student*, on motions recorded from the Teacher, because one policy is simpler to run on a real robot.

## Results

| Policy | Success rate | Successes / trials |
|---|:---:|:---:|
| Baseline | 62.0% | 186 / 300 |
| **Teacher** (two policies) | **94.3%** | 283 / 300 |
| **Student** (one policy) | **93.0%** | 93 / 100 |

This project covers only simulation, and we measured all of these results there. The transfer to the real robot (sim-to-real) will be a separate project.
