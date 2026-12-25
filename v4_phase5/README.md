# Robust pick-and-place by imitation learning (MuJoCo, FetchPickAndPlace-v4)

A small PyTorch network (3×256 MLP) learns pick-and-place from 200 scripted demonstrations, then is stress-tested, frozen, on conditions it never trained on.
**V2 is the main model. Everything here is simulation only.**

**V2 = behaviour cloning + demonstrations containing recoveries + observation-noise augmentation**, at the same budget as the baseline: 200 demos, 2,400 gradient steps, 3 training seeds.

Success = the block was really grasped and is within 5 cm of the goal at the end. Episodes that start at the goal are excluded. Each phase uses new test seeds.

## Where V2 helps
| Test | Baseline BC | **V2** | Filtered expert |
|---|---|---|---|
| Sensor noise 10 mm (V2 test, 300 seeds) | 28.4% | **87.9%** | not run |
| Sensor noise 10 mm (repeat, Phase 3, 300 seeds) | 30.9% | **90.3%** | 90.1% |
| Unseen sensor bias + drift + delay (Phase 3, 300 seeds) | 75.5% | **99.9%** | 95.1% |
| Same faults, grip limited to 60 N per finger (Phase 4, 200 seeds) | 61.0% | **93.4%** | 36.7% |

## New blocks and goals (Phase 5, 150 seeds, original grip)
The expert here is filtered *and told the block size*; V2 is told nothing.

| Change | Baseline BC | **V2** | Size-aware expert |
|---|---|---|---|
| Block 60 mm (trained on 50) | 80.4% | **100.0%** | 100.0% |
| Goal further out than in training | 78.5% | **99.3%** | 96.0% |
| Goal higher than in training | 43.1% | **98.9%** | 85.3% |
| **Weak spot:** block 30 mm | 52.7% | **78.8%** | 100.0% |
| **Weak spot:** block 80 mm | 8.9% | **71.9%** | 98.6% |

Averaged over all 9 changes, V2 minus baseline is +29.2 (25.7 to 33.0) points; V2 minus the size-aware expert is -3.4 (-4.6 to -2.1).

![Scenes](results/scenes.png)

## Ablation: both ingredients are needed (V2 test, 300 seeds)
| | No noise | Noise 5 mm | Noise 10 mm |
|---|---|---|---|
| Baseline BC | 98.5% | 85.2% | 28.4% |
| + noise augmentation only | 45.9% | 47.8% | 51.0% |
| + recovery demos only | 100% | 88.2% | 4.3% |
| **+ both (V2)** | 99.9% | 99.5% | **87.9%** |

## Negative results and limitations
- **Not a sim-to-real result.** No robot, no camera; the policy receives block position and clean velocities directly.
- **V2 does not beat a good classical controller overall.** A filtered expert ties it at 10 mm noise, beats it at a 2-step delay, and, when told the block size, beats it by about 3 points on average across the new blocks and goals.
- V2 is weak on 30 mm and 80 mm blocks, and on an 8 kg block with a capped grip (89.0%).
- Mass/friction randomisation during training (V2.1) gave no measurable benefit.
- The default simulated gripper is unrealistically strong (about 730 N per finger); limited-grip results are separate, marked experiments.
- One task, cubes only, three training seeds. V2's training labels use the true state, which only a simulator provides.

## CV bullet
> Built a reproducible MuJoCo pick-and-place imitation-learning benchmark (PyTorch, simulation only): recovery demos plus noise augmentation raised success at 10 mm sensor noise from 28% to 88% at equal data.
> Stress-tested the frozen policy on unseen sensor faults (99.9% vs 75.5% baseline) and new block sizes, masses and goals, with pre-specified seeds, and documented where a classical controller still wins.

Phase 5 details: `REPORT.md`. Protocol, committed before testing: `PROTOCOL.md`. Logs: `logs/`. Rebuild Phase 5: `pip install -r requirements.txt && ./run_all.sh`. Phases 1–4 are in their own archives.
