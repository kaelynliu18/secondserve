from __future__ import annotations

import numpy as np

from secondserve.sim.env import EnvConfig
from secondserve.sim.optim import OptimConfig, actions, optimise_clip, sep_cma_es
from tests.test_rl import _env


def test_sep_cma_es_finds_the_minimum_of_a_shifted_quadratic() -> None:
    target = np.linspace(-1.0, 1.0, 10)
    scale = np.linspace(1.0, 10.0, 10)

    def f(x: np.ndarray) -> float:
        return float(np.sum(scale * (x - target) ** 2))

    x, fx, hist = sep_cma_es(f, np.zeros(10), 0.5, 16, 300, np.random.default_rng(0))
    assert fx < 1e-8
    assert np.allclose(x, target, atol=1e-4)
    assert all(a >= b for a, b in zip(hist, hist[1:], strict=False))  # best never gets worse


def test_sep_cma_es_never_returns_worse_than_the_start() -> None:
    x0 = np.zeros(4)
    x, fx, _ = sep_cma_es(lambda x: float(np.sum(x**2)), x0, 1.0, 8, 3, np.random.default_rng(1))
    assert fx <= 0.0 and np.allclose(x, x0)


def test_actions_interpolate_between_knots() -> None:
    x = np.array([[0.0, 1.0], [2.0, -2.0]]).ravel()  # 2 joints x 2 knots
    a = actions(x, n_act=2, knots=2, n_steps=3)
    assert np.allclose(a, [[0.0, 2.0], [0.5, 0.0], [1.0, -2.0]])


def test_optimise_clip_stitches_windows_without_help_and_never_loses_to_zero() -> None:
    env = _env(config=EnvConfig(ground_support=True, stance_kappa=4.0))
    assert env.helper_scale == 0.0
    cfg = OptimConfig(window_s=0.15, step_s=0.1, knots=2, pop=6, gens=2)
    res = optimise_clip(env, cfg, t_end=0.3, log=lambda s: None)
    assert np.all(np.diff(res["t"]) > 0)  # one continuous rollout
    assert len(res["t"]) == len(res["qpos"]) == len(res["joint_mse"])
    for w in res["windows"]:
        assert w["cost"] <= w["cost_zero"] + 1e-12
    assert env.helper_scale == 0.0
