from __future__ import annotations

import numpy as np

from secondserve.sim.env import EnvConfig
from secondserve.sim.optim import (
    OptimConfig,
    actions,
    optimise_clip,
    sep_cma_es,
    upper_mse,
    window_cost,
)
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


def test_window_cost_adds_each_optional_term_with_its_weight() -> None:
    """Known answer: two steps, joint MSE 0.01, pelvis 0.1 m, velocity MSE 2, foot MSE 0.04,
    actions jumping by 1 over ctrl_dt 0.5 (squared rate 4 per joint, mean 2 over 2 joints)."""
    out = {"joint_mse": np.array([0.01, 0.01]), "pelvis_err": np.array([0.1, 0.1]),
           "vel_mse": np.array([2.0, 2.0]), "foot_mse": np.array([0.04, 0.04]),
           "slip": np.array([0.0, 0.5]), "hover": np.array([0.001, 0.003]),
           "pelvis_rot": np.array([0.04, 0.0]), "upper_mse": np.array([0.01, 0.03])}  # fmt: skip
    acts = np.array([[0.0, 0.0], [1.0, 0.0]])
    base = OptimConfig()
    assert np.isclose(window_cost(out, 2, base, acts, 0.5), 0.01 + 10 * 0.01)
    cfg = OptimConfig(vel_weight=0.5, foot_weight=3.0, smooth_weight=0.25, slip_weight=2.0,
                      sole_weight=100.0, pelvis_rot_weight=5.0, upper_weight=4.0)  # fmt: skip
    expected = 0.01 + 10 * 0.01 + 0.5 * 2.0 + 3.0 * 0.04 + 0.25 * 2.0 + 2.0 * 0.25 + 100 * 0.002
    expected += 5.0 * 0.02 + 4.0 * 0.02
    assert np.isclose(window_cost(out, 2, cfg, acts, 0.5), expected)
    assert np.isclose(window_cost(out, 4, base), 0.11 + 5.0 * 0.25)  # half done: fall term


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


def test_upper_mse_ignores_where_the_body_is_and_measures_how_it_is_posed() -> None:
    """Known answers: the same pose moved 1 m costs nothing (measured from the pelvis);
    turned by 90 deg about the pelvis, each body moves sqrt(2) x its horizontal distance."""
    rng = np.random.default_rng(0)
    xpos = rng.normal(size=(5, 3))
    ids, pelvis = [1, 2, 3, 4], 0
    assert upper_mse(xpos + [1.0, -2.0, 0.5], xpos, ids, pelvis) < 1e-24
    rel = xpos - xpos[pelvis]
    turned = xpos[pelvis] + rel @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
    expected = np.mean(2 * np.sum(rel[ids, :2] ** 2, axis=1))
    assert np.isclose(upper_mse(turned, xpos, ids, pelvis), expected)
    assert upper_mse(turned, xpos, [], pelvis) == 0.0
