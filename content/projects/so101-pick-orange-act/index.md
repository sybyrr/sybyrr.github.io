---
title: Robot Pick-and-Place with Imitation Learning
linkTitle: Robot Pick-and-Place with Imitation Learning
summary: We trained policies that move three oranges onto a plate with an SO-101 robot arm. The success rate in simulation rose from 62.0% to 94.3%.
description: An SO-101 robot arm moves three oranges onto a plate in Isaac Sim
weight: 1
kind: Team project
period: Sep. 2026 – present
hideMeta: true
tags: [Imitation Learning, ACT, Isaac Sim, LeRobot]
---

**Team project** · AIKU × HandS, Korea University · Sep. 2026 – present · 2nd place, Fall 2026 AIKU Conference

[Code](https://github.com/sybyrr/so101-pick-orange-act) · [README](https://github.com/sybyrr/so101-pick-orange-act/blob/main/README.en.md)

An SO-101 robot arm has to move three oranges onto a plate using only two camera images and its joint angles. We trained ACT policies in Isaac Sim, starting from 100 public human demonstrations. The baseline policy, trained only on these demonstrations, succeeded in 62.0% of the trials. We analyzed its failures, reduced the number of missed oranges, and added a second policy that recovers from the remaining misses. The success rate rose to 94.3%.

We measured all results on this page in simulation. The transfer to the real robot is still in progress.

{{< gallery >}}
baseline.webp | The baseline misses an orange and stalls until time runs out
teacher.webp | The Teacher stalls, then a second policy takes over and succeeds
student.webp | The Student, a single policy, moves all three oranges
{{< /gallery >}}

## Problem

![The policy takes two camera images and joint angles and outputs the next 50 joint targets](task.png)

A trial succeeds if all three oranges are on the plate within 30 seconds, and the gripper is more than 10 cm away from them for 1 second. The oranges start at random positions every time. The task was difficult for three reasons:

- **Small errors cause misses.** We replayed the same arm motion with the orange moved to a slightly different position. The arm still lifted the orange 88% of the time when the orange was 1 cm away, but only 12% of the time when it was 3 cm away.
- **One miss leads to a stall.** The human demonstrations contain almost no recovery from mistakes, so the policy does not go back for an orange it has missed. Of the baseline's 114 failures, 69 ended with the arm stalled until time ran out.
- **Performance varies between training runs.** With identical settings, the number of successes out of 50 trials ranged from 23 to 36 depending on the seed. A small evaluation therefore cannot tell a real improvement from chance.

## Approach

![The four steps of the pipeline and the success rate after each step](method.png)

**1. We collected corrections at the moment of failure.** We ran the baseline in simulation, and when the baseline made a mistake, a script briefly took over the arm and corrected the motion. We added the corrected segments to the training data. As in DAgger, the training data then contains correct actions for the states that the policy actually reaches. There are only 262 correction segments and they are short, so we sampled them more often until they filled half of every epoch. The scripts use orange coordinates from the simulator, but the policy never receives them.

![A correction moves the gripper over the orange just before it closes](correction.webp)

**2. We trained the policy without dropout.** When the policy picked up the farthest orange first, the gripper always closed to the same side of the orange, with a median offset of 13.8 mm. ACT uses dropout during training but not at inference, and we suspected that this difference caused the offset. When we turned dropout back on in the trained policy and averaged several predictions, the offset disappeared. We then retrained the policy with dropout 0, and the offset fell to 0.6 mm.

**3. We added a recovery policy that takes over after a stall.** We trained a second policy only on recovering from stalls. When the arm stalls, the recovery policy takes control, moves one orange, and returns control to the main policy. The program that detects a stall uses only camera images, joint angles, and past commands, so it does not need orange coordinates from the simulator. We call the two policies and the rules around them the *Teacher*.

**4. We trained one policy on the Teacher's motions.** The Teacher needs two policies and several rules, which makes it complicated to run on a real robot. We ran the Teacher on 500 new layouts, added the recorded motions to the training data, and trained a single policy, which we call the *Student*.

## Results

| Policy | Success rate | Successes / trials | 95% CI |
|---|:---:|:---:|:---:|
| Baseline: ACT on human demonstrations | 62.0% | 186 / 300 | 56–67% |
| + Corrections and camera augmentation | 77.0% | 231 / 300 | |
| + No dropout | 86.3% | 259 / 300 | |
| **Teacher:** + recovery policy, placing rules, weight EMA | **94.3%** | 283 / 300 | 91–96% |
| **Student:** a single policy | **93.0%** | 93 / 100 | 86–97% |

- For the first four rows, we trained policies with 6 seeds and ran each one on 50 layouts. We trained the Student with one seed and ran it on 100 layouts.
- The Teacher also succeeded 480 times (96.0%) on 500 new layouts that we did not use to choose the configuration.
- The simulator gives slightly different results even under identical conditions. When we evaluated the Teacher a second time on the same layouts, it succeeded 276 times out of 300 (92.0%).

## Limitations

- **Real robot:** Because of a hardware component issue, we have only confirmed that motions from simulation can be replayed on the real arm. We have not measured the success rate on the real arm yet.
- **Remaining failures:** In 12 of the Teacher's 17 failures, an orange bounced to a place the arm cannot reach.
