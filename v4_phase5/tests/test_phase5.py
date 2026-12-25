import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, "scripts")
from common import policy
from pickplace.env import make_env
from pickplace.faults import CONDS as FAULTS, run_episode_v3
from pickplace.gripper import Gripper
from pickplace.scene import Scene, run_episode_v5


@pytest.fixture
def env():
    e = make_env(); yield e; e.close()


def test_blocks_are_new():
    from evaluate_scenes import TEST
    lo = [(0, 10_000), (100_000, 101_000), (200_000, 200_200), (300_000, 300_300), (400_000, 400_300), (500_000, 500_300), (600_000, 600_200)]
    assert not any(a <= s < b for s in TEST for a, b in lo)


@pytest.mark.parametrize("force", [None, 245])
def test_default_scene_matches_phase4_runner(env, force):
    pol, sc = policy("v2"), Scene(env, force=force)
    a = run_episode_v5(env, sc, pol, 100_601, **FAULTS["combined_low"])
    e2 = make_env(); Gripper(e2).set(force)  # exactly how Phase 4 configured it
    assert a == run_episode_v3(e2, pol, 100_601, **FAULTS["combined_low"])


@pytest.mark.parametrize("edge", [.03, .08])
def test_block_rests_on_table(env, edge):
    sc = Scene(env, edge=edge)
    for s in (1, 2, 3):
        o, _ = env.reset(seed=s); o = sc.after_reset(o, s)
        z = o["observation"][5]
        assert np.isclose(z, .4 + edge / 2, atol=1e-6)
        for _ in range(10):
            o, *_ = env.step(np.array([0, 0, 0, 1.0]))
        assert abs(o["observation"][5] - z) < .002  # neither falls nor is ejected


def test_mass_and_size_applied(env):
    Scene(env, edge=.06, mass=8.0); m = env.unwrapped.model
    assert m.body("object0").mass[0] == 8 and m.geom("object0").size[0] == .03
    assert np.allclose(m.body("object0").inertia, 8 * .06 ** 2 / 6)
    with pytest.raises(RuntimeError):
        Scene(env)  # reuse would stack changes


def test_goals_outside_training_range_and_paired():
    for g in ("wide", "high"):
        env = make_env(); sc = Scene(env, goal=g)
        for s in range(20):
            o, _ = env.reset(seed=s); a = sc.after_reset(o, s)["desired_goal"]
            o, _ = env.reset(seed=s); assert np.array_equal(a, sc.after_reset(o, s)["desired_goal"])
            d = a - env.unwrapped.initial_gripper_xpos
            assert (.15 <= np.abs(d[:2]).max() <= .25) if g == "wide" else .45 <= a[2] - env.unwrapped.height_offset <= .6


def test_frozen_checkpoints():
    for f, h in json.load(open("checkpoints/SHA256.json")).items():
        assert hashlib.sha256(Path("checkpoints", f).read_bytes()).hexdigest() == h


def test_metrics_match_raw_rows():
    S, R = json.load(open("results/scenes_metrics.json")), list(csv.DictReader(open("results/scenes_per_episode.csv")))
    assert len(R) == 24_000
    for c, d in S["policies"].items():
        for a, v in d.items():
            r = [x["grasp_transport_success"] == "True" for x in R if (x["condition"], x["policy"], x["initially_at_goal"]) == (c, a, "False")]
            assert len(r) == v["nontrivial_episodes"] and np.isclose(np.mean(r), v["grasp_transport_success"])
