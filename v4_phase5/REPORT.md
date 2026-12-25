# Phase 5: explaining the capped-grip oddity, and stress-testing new blocks and goals

Nothing was trained. Clean BC and V2 are the frozen V2-release checkpoints (3 training seeds each).

## 5A. Why was clean BC better *with* sensor faults under a capped grip?
Validation seeds only, so this is diagnosis, not a test result.

![Diagnosis](results/diagnosis.png)

1. **Delay is the cause; bias and drift are not.** At the 245 N cap a one-step delay alone lifts clean BC from 73% to 82%, matching all faults together (80%).
   Bias (69%) and drift (68%) alone do not. With the original grip, delay hurts instead (97% to 77%).
2. **The cap breaks clean BC's timing.** With capped, lighter fingers it starts closing about 29 mm above the block's centre instead of 23 mm, and contact takes 2 steps instead of 1.
   With the delay it closes at about 19 mm. (Medians, averaged over training seeds.)
3. **Interventions on separate validation seeds** (100 per training seed): the delay effect repeats, 75% to 87%. Freezing the arm until both fingers touch gives 83%, better in all 3 training seeds.
   Delaying only the finger readings (70%) or everything except them (71%) does not help.

**Conclusion.** The delay accidentally offsets a timing mismatch: clean BC copied the timing of a stronger, faster-settling gripper. Lifting before the grip is ready explains part of it: waiting for contact
recovers about a third of the gap to the original grip. **The rest is not explained.** The delay gain is also uneven across training seeds (+2, +26, +6 points). It is an accident of this setup, not a reason to add delay.

Extra finding: force limit and finger inertia matter separately. Capping force *without* lightening the fingers leaves clean BC at 7%; lightening them without a cap leaves 90%.

## 5B. New blocks and goals (test seeds 700000–700149, 150 per scene)
One change at a time, no sensor faults. Success as in earlier phases, 95% intervals. Bold = interval excludes 0. Training used a 50 mm, 2 kg block and goals within ±15 cm and up to 45 cm high.
**Primary result:** V2 − clean, averaged over the 9 changed scenes with the original grip. Single scenes are secondary, with no multiplicity correction.

![Scenes](results/scenes.png)

### Original grip
| Scene | Filtered expert | Same, told block size | BC clean | V2 | V2 − clean | V2 − size-aware expert |
|---|---|---|---|---|---|---|
| Unchanged | 100.0% (100–100) | 100.0% (100–100) | 98.2% (96–100) | 100.0% (100–100) | +1.8 (0.0 to 4.3) | +0.0 (0.0 to 0.0) |
| Block 30 mm | 97.9% (95–100) | 100.0% (100–100) | 52.7% (39–65) | 78.8% (73–85) | **+26.0 (10.7 to 42.7)** | **-21.2 (-27.4 to -15.1)** |
| Block 40 mm | 100.0% (100–100) | 100.0% (100–100) | 83.8% (76–91) | 99.8% (99–100) | **+16.0 (8.9 to 23.5)** | -0.2 (-1.4 to 0.0) |
| Block 60 mm | 0.0% (0–0) | 100.0% (100–100) | 80.4% (63–93) | 100.0% (100–100) | **+19.6 (6.8 to 37.0)** | +0.0 (0.0 to 0.0) |
| Block 70 mm | 0.0% (0–0) | 98.6% (97–100) | 49.1% (42–56) | 99.8% (99–100) | **+50.7 (43.4 to 58.0)** | +1.1 (-0.5 to 3.4) |
| Block 80 mm | 0.0% (0–0) | 98.6% (97–100) | 8.9% (3–16) | 71.9% (65–79) | **+63.0 (55.2 to 70.1)** | **-26.7 (-33.6 to -19.9)** |
| Block 0.2 kg | 100.0% (100–100) | 100.0% (100–100) | 93.4% (88–99) | 99.5% (98–100) | **+6.2 (1.4 to 11.6)** | -0.5 (-1.6 to 0.0) |
| Block 8 kg | 100.0% (100–100) | 100.0% (100–100) | 95.2% (91–98) | 100.0% (100–100) | **+4.8 (1.6 to 8.7)** | +0.0 (0.0 to 0.0) |
| Goal further out | 96.0% (93–99) | 96.0% (93–99) | 78.5% (71–86) | 99.3% (98–100) | **+20.8 (13.4 to 28.2)** | +3.4 (0.0 to 6.9) |
| Goal higher | 85.3% (79–91) | 85.3% (79–91) | 43.1% (30–56) | 98.9% (97–100) | **+55.8 (43.1 to 67.8)** | **+13.6 (8.0 to 19.3)** |
| **Average of 9 changed scenes** | | | | | **+29.2 (25.7 to 33.0)** | **-3.4 (-4.6 to -2.1)** |

### Grip capped at 245 N per finger
| Scene | Filtered expert | Same, told block size | BC clean | V2 | V2 − clean | V2 − size-aware expert |
|---|---|---|---|---|---|---|
| Unchanged | 100.0% (100–100) | 100.0% (100–100) | 78.3% (70–87) | 99.8% (99–100) | **+21.5 (12.3 to 30.1)** | -0.2 (-0.9 to 0.0) |
| Block 30 mm | 97.9% (95–100) | 100.0% (100–100) | 41.8% (30–55) | 81.5% (73–90) | **+39.7 (21.2 to 57.5)** | **-18.5 (-26.7 to -10.3)** |
| Block 40 mm | 100.0% (100–100) | 100.0% (100–100) | 72.1% (64–81) | 99.1% (97–100) | **+26.9 (19.2 to 34.9)** | -0.9 (-2.7 to 0.0) |
| Block 60 mm | 0.0% (0–0) | 100.0% (100–100) | 44.5% (24–64) | 99.5% (98–100) | **+55.0 (35.6 to 75.3)** | -0.5 (-1.6 to 0.0) |
| Block 70 mm | 0.0% (0–0) | 98.6% (97–100) | 1.4% (0–3) | 99.8% (99–100) | **+98.4 (96.6 to 99.8)** | +1.1 (-0.7 to 3.4) |
| Block 80 mm | 0.0% (0–0) | 98.6% (97–100) | 0.7% (0–2) | 61.4% (52–70) | **+60.7 (50.7 to 70.1)** | **-37.2 (-47.0 to -28.1)** |
| Block 0.2 kg | 100.0% (100–100) | 100.0% (100–100) | 84.0% (76–92) | 100.0% (100–100) | **+16.0 (8.2 to 24.0)** | +0.0 (0.0 to 0.0) |
| Block 8 kg | 97.9% (95–100) | 97.9% (95–100) | 67.1% (56–78) | 89.0% (84–94) | **+21.9 (8.9 to 34.7)** | **-8.9 (-14.8 to -3.4)** |
| Goal further out | 95.3% (92–99) | 95.3% (92–99) | 49.2% (41–58) | 97.1% (95–99) | **+47.9 (38.9 to 56.4)** | +1.8 (-2.0 to 5.6) |
| Goal higher | 87.3% (82–93) | 87.3% (82–93) | 2.2% (0–5) | 98.7% (96–100) | **+96.4 (92.4 to 100.0)** | **+11.3 (6.0 to 16.9)** |
| **Average of 9 changed scenes** | | | | | **+51.4 (45.3 to 57.1)** | **-5.7 (-7.5 to -4.0)** |

### What the numbers say
- **V2 beats clean BC in every changed scene**, with either grip.
- **V2 loses to a size-aware filtered expert** by a few points on average. That expert is told the block size; V2 is not.
- **The plain filtered expert scores 0% on blocks of 60 mm and up.** Its "am I holding it?" width threshold is fixed for 50 mm. This is a brittle constant, easily fixed, so V2's huge margin there should not be advertised.
- **Negative results for V2:** 30 mm blocks (never grasps about 1 in 5), 80 mm blocks (grips, but stops short of the goal), and 8 kg with the capped grip.
- **V2 extrapolates well** to 40–70 mm blocks and to goals up to 10 cm further out and 15 cm higher than in training.

## Failure taxonomy (share of episodes not already at goal)
![Failures](results/failures.png)

**V2, original grip**
| Scene | Success | Never grasped | Dropped | Held, not at goal | At goal, no firm grasp |
|---|---|---|---|---|---|
| Unchanged | 100% | 0% | 0% | 0% | 0% |
| Block 30 mm | 79% | 20% | 1% | 1% | 0% |
| Block 40 mm | 100% | 0% | 0% | 0% | 0% |
| Block 60 mm | 100% | 0% | 0% | 0% | 0% |
| Block 70 mm | 100% | 0% | 0% | 0% | 0% |
| Block 80 mm | 72% | 0% | 2% | 26% | 0% |
| Block 0.2 kg | 100% | 0% | 0% | 0% | 0% |
| Block 8 kg | 100% | 0% | 0% | 0% | 0% |
| Goal further out | 99% | 0% | 1% | 0% | 0% |
| Goal higher | 99% | 0% | 0% | 1% | 0% |

**V2, 245 N cap**
| Scene | Success | Never grasped | Dropped | Held, not at goal | At goal, no firm grasp |
|---|---|---|---|---|---|
| Unchanged | 100% | 0% | 0% | 0% | 0% |
| Block 30 mm | 82% | 17% | 0% | 1% | 0% |
| Block 40 mm | 99% | 0% | 0% | 0% | 0% |
| Block 60 mm | 100% | 0% | 0% | 0% | 0% |
| Block 70 mm | 100% | 0% | 0% | 0% | 0% |
| Block 80 mm | 61% | 2% | 1% | 36% | 0% |
| Block 0.2 kg | 100% | 0% | 0% | 0% | 0% |
| Block 8 kg | 89% | 8% | 2% | 0% | 1% |
| Goal further out | 97% | 2% | 0% | 1% | 0% |
| Goal higher | 99% | 0% | 0% | 1% | 0% |

**BC clean, original grip**
| Scene | Success | Never grasped | Dropped | Held, not at goal | At goal, no firm grasp |
|---|---|---|---|---|---|
| Unchanged | 98% | 1% | 0% | 0% | 0% |
| Block 30 mm | 53% | 13% | 1% | 33% | 0% |
| Block 40 mm | 84% | 5% | 0% | 11% | 0% |
| Block 60 mm | 80% | 0% | 0% | 19% | 0% |
| Block 70 mm | 49% | 0% | 0% | 50% | 0% |
| Block 80 mm | 9% | 28% | 6% | 57% | 0% |
| Block 0.2 kg | 93% | 4% | 0% | 3% | 0% |
| Block 8 kg | 95% | 1% | 3% | 1% | 0% |
| Goal further out | 79% | 6% | 5% | 11% | 0% |
| Goal higher | 43% | 19% | 11% | 27% | 0% |

**BC clean, 245 N cap**
| Scene | Success | Never grasped | Dropped | Held, not at goal | At goal, no firm grasp |
|---|---|---|---|---|---|
| Unchanged | 78% | 12% | 3% | 7% | 0% |
| Block 30 mm | 42% | 43% | 1% | 13% | 2% |
| Block 40 mm | 72% | 22% | 2% | 4% | 0% |
| Block 60 mm | 45% | 31% | 2% | 23% | 0% |
| Block 70 mm | 1% | 74% | 5% | 19% | 0% |
| Block 80 mm | 1% | 72% | 12% | 16% | 0% |
| Block 0.2 kg | 84% | 11% | 2% | 4% | 0% |
| Block 8 kg | 67% | 18% | 5% | 8% | 2% |
| Goal further out | 49% | 34% | 6% | 11% | 0% |
| Goal higher | 2% | 76% | 10% | 12% | 0% |

## Limits
- Simulation only, one block shape (cube), no sensor faults in 5B, one factor changed at a time.
- Size changes keep mass at 2 kg, so density changes. Friction is unchanged.
- V2's weak scenes were already visible in validation. No retraining was attempted: there was not enough time to do a matched experiment properly.
- 150 seeds and 3 training seeds per policy; intervals are approximate. An interval of 100–100 means no failures were seen, not that none can happen.

## Verification
- `logs/`: feasibility, diagnosis, interventions, test and unit-test output.
- A unit test first failed because `Scene` stacked changes when applied twice to one environment. Every experiment uses one fresh environment per scene, so no result was affected
  (cells were re-run after the fix and matched exactly). Reuse now raises an error.
