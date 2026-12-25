# Phase 5 protocol (committed before any Phase 5 test seed was run)

Frozen: `clean` and `v2` checkpoints (training seeds 0-2), and the Phase 3 filtered expert (weight 0.2). No retraining.
Extra control: `expert_size_aware`, the same filtered expert but TOLD the block edge (its grip-width threshold otherwise only
fits a 50 mm block). It has information no other policy has.

**5A diagnosis**, validation only: grip change x sensor fault on seeds 100500-100599, then interventions on seeds 100700-100799.

**5B stress test.** Scenes, one change at a time, no sensor faults:
- block edge 30 / 40 / 60 / 70 / 80 mm (training 50 mm; mass kept at 2 kg)
- block mass 0.2 / 8 kg (training 2 kg)
- goal_wide: goal outside the +-15 cm training square, up to 25 cm; goal_high: 45-60 cm up (training reaches 45 cm)
- each with the original grip and with the 245 N per finger cap (light fingers) from Phase 4
- Feasibility rule on validation seeds 100600-100659: better filtered expert >= 80% at original grip. All scenes passed, all are tested.
- Known from validation, before the test: V2 is weak at 30 mm (78%) and 80 mm (70%), and at 8 kg with capped grip (75%).
- Test: 150 new seeds, 700000-700149, same resets and goals for every policy. Metric and exclusions as before.
- PRIMARY: v2 - clean, averaged with equal weight over the 9 changed scenes at original grip, 95% paired two-way bootstrap.
  Secondary: the same average against each expert and at 245 N; every scene separately (no multiplicity correction).
- Failure taxonomy: never_grasped, dropped, held_not_at_goal, success_without_grasp (at goal without a firm two-finger grasp).
