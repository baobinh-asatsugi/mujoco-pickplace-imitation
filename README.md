# Portfolio update: V4 Phase 5

The latest standalone benchmark is in [v4_phase5/README.md](v4_phase5/README.md), with [report](v4_phase5/REPORT.md), [protocol](v4_phase5/PROTOCOL.md), frozen model checkpoints, raw episode results, plots and test logs. V4 evaluates the frozen V2 policy under shifted block sizes, masses and goals. Across nine changed scenes, V2 improves grasp-and-transport success by 29.2 percentage points versus baseline BC but trails the size-aware expert by 3.4 points. Simulation only; not a sim-to-real result. Previous V1 benchmark below is preserved.

![Phase 5 results](v4_phase5/results/scenes.png)

---

# Reliable Pick-and-Place in MuJoCo: an Imitation-Learning Benchmark

A small, fully reproducible benchmark on the Gymnasium-Robotics **FetchPickAndPlace-v4** task (7-DoF Fetch arm, MuJoCo physics). It compares four policies:

1. **Random**: uniform random actions (lower bound).
2. **Scripted expert**: a deterministic, *stateless* waypoint controller written for this project.
3. **Behaviour cloning (BC)**: a 3×256 MLP trained by MSE regression on 200 expert demonstrations.
4. **BC + DAgger**: one bounded improvement attempt. It starts from only 25 demos, then adds 3 rounds of learner rollouts relabelled by the expert.

All numbers below come from `results/metrics.json`, produced by `scripts/evaluate.py` on **held-out test seeds** (200000+). Those seeds were never used for data collection, training or tuning. Everything runs CPU-only in about 10 minutes.

![demo](results/demo.gif)

*Left to right: random, scripted expert, BC. The first three clips are nominal test seeds. The last clip adds σ = 10 mm observation noise, where all three fail.*

## Headline results (unseen test seeds, 50-step episodes)

| Condition | Policy | Success (95% CI) | Steps to success* | Final goal dist. | Latency / action |
|---|---|---|---|---|---|
| Nominal (200 eps) | Random | 4.0% (2.0–7.7) | 1.0 | 24.3 cm | 0.01 ms |
| | Scripted expert | **100%** (98.1–100) | 17.6 | 0.07 cm | 0.03 ms |
| | BC (200 demos) | **99.0%** (96.4–99.7) | 18.4 | 0.58 cm | 0.16 ms |
| | BC + DAgger (25 + 75) | 91.0% (86.2–94.2) | 18.9 | 3.66 cm | 0.16 ms |
| Obs. noise σ = 5 mm (100 eps) | Scripted expert | 69% (59–77) | 27.5 | 7.1 cm | 0.02 ms |
| | BC | **84%** (76–90) | 19.1 | 5.2 cm | 0.26 ms |
| | BC + DAgger | 81% (72–87) | 22.0 | 6.7 cm | 0.27 ms |
| Obs. noise σ = 10 mm (100 eps) | Scripted expert | 6% (3–12) | 1.0 | 23.7 cm | 0.02 ms |
| | BC | 36% (27–46) | 19.7 | 17.7 cm | 0.17 ms |
| | BC + DAgger | **41%** (32–51) | 23.0 | 14.8 cm | 0.13 ms |
| Block shifted 5 cm after reset (100 eps) | Scripted expert | **100%** (96–100) | 18.7 | 0.08 cm | 0.02 ms |
| | BC | 95% (89–98) | 19.2 | 1.6 cm | 0.14 ms |
| | BC + DAgger | 88% (80–93) | 19.9 | 4.6 cm | 0.21 ms |

\* Mean first step at which the block is within 5 cm of the goal, over successful episodes only.
Random scores 1–5% in every condition (full table: `results/summary.csv`). Its successes all occur at step 1: about 4% of seeds sample a goal that is already within 5 cm of the block. This tolerance is the standard Fetch success threshold (`distance_threshold = 0.05`), so those episodes are inherited free successes for every policy.
Latency is measured for the policy call alone: batch 1, single-thread PyTorch, on a 4-vCPU cloud VM. One environment step takes about 0.6 ms.

![success](results/success_by_condition.png)

### Failure modes (classified per episode in `pickplace/rollout.py`)

| | missed object | pushed, no grasp | dropped / released | held, not at goal | success |
|---|---|---|---|---|---|
| Nominal: random | 172 | 8 | 12 | 0 | 8 |
| Nominal: BC | 0 | 0 | 1 | 1 | 198 |
| Nominal: BC + DAgger | 17 | 0 | 0 | 1 | 182 |
| σ = 10 mm: expert | 75 | 0 | 19 | 0 | 6 |
| σ = 10 mm: BC | 1 | 5 | 52 | 6 | 36 |

Per-seed results for every policy and condition: `results/per_episode.csv`.

## Findings

1. **A good, *stateless* expert makes BC easy.** With 200 demos (10,000 state–action pairs), BC matches the expert within the confidence interval: 99.0% versus 100%. Action-regression validation MSE is 6.4e-4.
2. **Data efficiency is the real story.** Measured on 100 *validation* seeds, with 3 training seeds per point and a fixed 2,400 gradient steps, BC success climbs steeply with the number of demos:

   | Demos | 5 | 10 | 25 | 50 | 100 | 200 |
   |---|---|---|---|---|---|---|
   | BC success | 2–3% | 12–22% | 55–70% | 90–97% | 97–99% | 98–100% |

   ![data efficiency](results/data_efficiency.png)
3. **DAgger did *not* beat plain BC at a matched label budget here.** Starting from 25 demos, DAgger raised validation success from 70% to 90% after 100 expert-labelled episodes. Plain BC on 100 clean demos reaches 97–99%. On nominal test seeds DAgger fails mostly by *missing the object* (17/200).
   My hypothesis, which I have not tested: relabelled learner states include awkward recovery situations. The expert's labels there jump discontinuously between "approach" and "descend", which is harder for a small MLP to fit.
   DAgger's only advantage is a small, statistically weak edge under σ = 10 mm noise: 41% versus 36%, with overlapping confidence intervals.
4. **The learned policy is more robust to sensor noise than the controller it imitates.** At σ = 5 mm the expert drops to 69% and BC holds 84%; at σ = 10 mm the expert collapses to 6%, essentially only the free successes, while BC keeps 36%.
   The expert relies on hard thresholds: 1 cm xy alignment, and a "holding" test based on finger width and the block's offset. Noisy readings flip those decisions, so the expert never descends ("missed object", 75/100) or opens mid-transport. The MLP's smoother mapping degrades more gracefully, but its dominant failure is still dropping the block (52/100).
5. Shifting the block 5 cm after reset barely affects either the expert (100%) or BC (95%). The planar shift mostly keeps the block within the training distribution.

### How the expert was debugged (Phase 1)

The first controller version solved 192/200 training seeds. Tracing the failing episodes phase by phase showed the cause: a held block hangs about 2 cm below the grip point, and during transport it drifted past my 2 cm "near" tolerance. The stateless controller then decided it was *not* holding anything and opened the gripper.
Widening the holding check to −3.5…+1 cm, and steering the *block* rather than the gripper onto the goal, gave 500/500 on training seeds. Tightening the grasp-width threshold or waiting for the fingers to settle did not help. A higher gain (10 versus 6) cut mean time-to-goal from 27.9 to 18.0 steps.

## Method details

- **Environment:** `FetchPickAndPlace-v4` from gymnasium-robotics 1.4.3 on MuJoCo 4.2.0. Episodes last 50 steps at dt = 0.04 s; the reward is sparse; success means the block is within 5 cm of the goal at the final step. In half of the episodes the goal is in the air.
- **Actions:** 4-d in [−1, 1]: Cartesian end-effector displacement (×5 cm) plus a gripper command (+1 open, −1 close).
- **Policy input:** the 25-d `observation` vector concatenated with the 3-d `desired_goal`.
- **Seed splits** (`pickplace/env.py`):

  | Split | Seeds | Used for |
  |---|---|---|
  | train | 0–9999 | Demos use 0–199; DAgger rollouts use 5000–5074 |
  | validation | 100000–100999 | Validation loss, data sweep, DAgger monitoring |
  | test | 200000–200999 | Final evaluation only |

  No hyperparameter was chosen using test seeds.
- **Expert** (`pickplace/policies.py`): the phase (approach → descend → grasp → transport) is re-inferred from the current observation every step, using a P-controller with gain 10. Because the expert is stateless, a memoryless MLP can represent it, and it can relabel arbitrary learner states for DAgger.
- **BC** (`pickplace/bc.py`): MLP 28→256→256→256→4 with ReLU, tanh output and input standardisation. Trained with Adam (lr 1e-3, cosine schedule), batch 256 and 2,400 gradient steps, using MSE on all four action dimensions.
- **Robustness conditions:**
  - *Observation noise:* zero-mean Gaussian noise on the gripper, block and finger positions the policy sees (relative position recomputed); the physics is unaffected.
  - *Block shift:* after reset, the block is moved 5 cm in a random planar direction.
- **Failure modes:**
  - *success*
  - *held, not at goal:* the gripper is holding the lifted block at the end, but too far from the goal
  - *dropped / released:* the block was lifted or held at some point, but not at the end
  - *pushed, no grasp:* the block moved more than 2 cm in the plane without being lifted
  - *missed object:* none of the above happened

## Reproduce

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e .
# headless rendering needs OSMesa (Debian/Ubuntu): apt-get install -y libosmesa6
./run_all.sh        # smoke test -> demos -> BC -> sweep -> DAgger -> eval -> figures -> video -> tests
```

Individual steps:

| Command | Output |
|---|---|
| `python scripts/smoke_test.py` | Dependency, env and headless-render check |
| `python scripts/collect_demos.py` | `data/demos_{train,val}.npz` |
| `python scripts/train_bc.py` | `checkpoints/bc.pt`, `checkpoints/bc_log.json` (loss history) |
| `python scripts/sweep_data.py` | `results/data_efficiency_val.json` |
| `python scripts/dagger.py` | `checkpoints/bc_dagger.pt`, `checkpoints/bc_dagger_log.json` |
| `python scripts/evaluate.py` | `results/metrics.json`, `summary.csv`, `per_episode.csv` |
| `python scripts/make_figures.py` and `python scripts/make_video.py` | PNG figures, `demo.mp4`, `demo.gif` |
| `pytest -q` | 8 unit and integration tests |

The full pipeline was re-run from scratch in a clean copy and reproduced `results/metrics.json` exactly (see *Verification* below). Total wall-clock time is about 10 minutes on 4 vCPUs, with no GPU.

```
pickplace/   env.py (env, obs layout, seed splits) · policies.py (random, expert) · bc.py (MLP, training) · rollout.py (episode runner, metrics, failure modes, perturbations)
scripts/     smoke_test · collect_demos · train_bc · sweep_data · dagger · evaluate · make_figures · make_video
tests/       test_pickplace.py
results/     metrics.json · summary.csv · per_episode.csv · data_efficiency_val.json · *.png · demo.mp4 · demo.gif
checkpoints/ bc.pt · bc_dagger.pt · training logs
```

## Limitations (read before citing any number)

- **Simulation only.** Nothing here was run on a real robot. Fetch in MuJoCo has idealised contacts and a mocap-driven end effector (no joint-level control), and it gives perfect state observations: no camera, no perception.
- **State-based, not vision-based.** Policies see the exact block pose. The observation-noise test is a crude proxy for perception error, not a substitute for it.
- **Single task and single object.** One cube, one table and fixed dynamics, with no domain randomisation of mass, friction or size.
- The expert was hand-written for this environment. BC's near-perfect nominal score says more about how clean and consistent these demonstrations are than about BC in general; human demonstrations would be noisier and multimodal.
- **Modest sample sizes:** 200 nominal and 100 robustness episodes per policy. Differences with overlapping CIs (such as DAgger versus BC under noise) are not significant.
- **DAgger was given one bounded attempt** with default hyperparameters (3 iterations, no β-mixing, no tuning). A better-tuned version could do better.
- **About 4% of seeds are trivially successful at step 1** (goal sampled near the block). They are included for all policies, as in the standard benchmark.

## Provenance and portfolio use

This is a personal portfolio benchmark generated with Claude Code assistance and run in its cloud environment. It is a simulation-only project, not a VinDynamics or hardware experiment. The reported benchmark results are preserved from the exported run; importing the export does not establish independent authorship or independently reproduce its results. Review the code and reproduce tests before making personal contribution claims.

A factual description is: "MuJoCo/Gymnasium-Robotics pick-and-place benchmark comparing a scripted expert, behaviour cloning, and DAgger on nominal and perturbed simulated episodes. The archived evaluation reports 99% nominal success for BC across 200 held-out episodes."
## Verification

- `pytest -q`: 8 passed.
- `scripts/smoke_test.py`: OK (FetchPickAndPlace-v4, MuJoCo 4.2.0, torch 2.16.0+cpu, 480×480 headless frame).
- Clean-copy re-run of `./run_all.sh` (fresh demos, training, sweep, DAgger, evaluation) produced byte-identical `metrics.json`, `summary.csv`, `per_episode.csv`, `data_efficiency_val.json` and DAgger logs, apart from the latency timings, which are wall-clock measurements.

Built and run on an Anthropic-hosted Claude Code cloud VM (Linux, 4 vCPU, CPU-only).
