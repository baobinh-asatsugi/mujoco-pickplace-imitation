import os

import numpy as np
import pytest
import torch

from pickplace.bc import MLP, BCPolicy, train
from pickplace.env import SEEDS, flat_obs, make_env, seeds
from pickplace.policies import RandomPolicy, ScriptedExpert
from pickplace.rollout import run_episode

MODES = {"success", "held_not_at_goal", "dropped_or_released", "pushed_no_grasp", "missed_object"}


@pytest.fixture(scope="module")
def env():
    e = make_env()
    yield e
    e.close()


def test_seed_splits_disjoint():
    names = list(SEEDS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not set(SEEDS[a]) & set(SEEDS[b])


def test_reset_is_deterministic(env):
    a, _ = env.reset(seed=123)
    b, _ = env.reset(seed=123)
    np.testing.assert_array_equal(flat_obs(a), flat_obs(b))
    assert flat_obs(a).shape == (28,)


def test_expert_is_stateless_and_bounded(env):
    obs, _ = env.reset(seed=1)
    ex = ScriptedExpert()
    a1, a2 = ex(obs), ex(obs)
    np.testing.assert_array_equal(a1, a2)
    assert a1.shape == (4,) and np.all(np.abs(a1) <= 1)


def test_expert_solves_train_seeds(env):
    rs = [run_episode(env, ScriptedExpert(), s) for s in seeds("train", 10)]
    assert all(r["success"] for r in rs)
    assert all(r["failure_mode"] == "success" for r in rs)


def test_random_policy_reproducible(env):
    r1 = run_episode(env, RandomPolicy(), 5)
    r2 = run_episode(env, RandomPolicy(), 5)
    assert r1["final_goal_dist"] == r2["final_goal_dist"]
    assert r1["failure_mode"] in MODES


def test_noise_and_shift_conditions_run(env):
    for kw in ({"obs_noise": 0.01}, {"obj_shift": 0.05}):
        r = run_episode(env, ScriptedExpert(), 0, **kw)
        assert r["failure_mode"] in MODES and r["final_goal_dist"] >= 0


def test_bc_train_reduces_loss():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(512, 28)).astype(np.float32)
    Y = np.tanh(X[:, :4]).astype(np.float32)
    m, arch, hist = train(X, Y, X[:64], Y[:64], steps=200)
    assert hist[-1]["train_mse"] < hist[0]["train_mse"]
    out = m(torch.as_tensor(X[:3]))
    assert out.shape == (3, 4) and torch.all(out.abs() <= 1)


@pytest.mark.skipif(not os.path.exists("checkpoints/bc.pt"), reason="no trained checkpoint")
def test_bc_checkpoint_loads_and_acts(env):
    pol = BCPolicy.load("checkpoints/bc.pt")
    obs, _ = env.reset(seed=seeds("val", 1)[0])
    a = pol(obs)
    assert a.shape == (4,) and np.all(np.abs(a) <= 1)
    assert isinstance(pol.model, MLP)
