"""Known-answer tests for whole-body inverse kinematics."""

from __future__ import annotations

import mujoco
import numpy as np

from secondserve.athlete.mjcf import BALL_JOINTS, to_mjcf
from secondserve.athlete.segments import TREE
from secondserve.kinematics.ik import fit_ik
from tests.test_body_model import _toy_segments

# Three non-collinear markers per segment (and one on each hand), positions in segment frames.
SITES = {
    name: [(f"{name}_{k}", np.array(p)) for k, p in enumerate(
        [[0.04, 0, -0.05], [0, 0.04, -0.15], [-0.03, -0.03, -0.25]]
        if not name.endswith("hand") else [[0, 0, -0.1]]
    )]
    for name, _, _ in TREE
}  # fmt: skip
NAMES = [m for v in SITES.values() for m, _ in v]


def _balls(m: mujoco.MjModel) -> list[str]:
    """Ball joints that exist in this model (the racket grip only exists with a racket)."""
    names = {m.joint(i).name for i in range(m.njnt)}
    return sorted(j for j in BALL_JOINTS if j in names)


def _model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(to_mjcf(_toy_segments(), "toy", sites=SITES))


def _markers(m: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    d = mujoco.MjData(m)
    out = np.zeros((len(qpos), len(NAMES), 3))
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        out[t] = [d.site(f"m_{n}").xpos for n in NAMES]
    return out


def _random_qpos(m: mujoco.MjModel, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = np.zeros((n, m.nq))
    q[:, :3] = rng.normal(0, 0.1, (n, 3)) + [0, 0, 1]
    ax = rng.normal(size=(n, 3))
    ang = rng.uniform(0, 0.5, n)
    q[:, 3] = np.cos(ang / 2)
    q[:, 4:7] = np.sin(ang / 2)[:, None] * ax / np.linalg.norm(ax, axis=1, keepdims=True)
    q[:, 7:] = rng.uniform(-0.6, 0.6, (n, m.nq - 7))
    for j in _balls(m):
        adr = m.joint(j).qposadr[0]
        v = rng.normal(size=(n, 4))
        q[:, adr : adr + 4] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return q


def test_ik_recovers_known_pose_from_perturbed_start() -> None:
    m = _model()
    truth = _random_qpos(m, 5, seed=3)
    start = truth.copy()
    start[:, :3] += 0.03
    hinge = [
        m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    start[:, hinge] += np.random.default_rng(4).normal(0, 0.15, (len(start), len(hinge)))
    for j in _balls(m):  # rotate each shoulder start by about 0.2 rad
        dv = np.zeros(m.nv)
        dof = m.joint(j).dofadr[0]
        dv[dof : dof + 3] = [0.12, -0.1, 0.1]
        for row in start:
            mujoco.mj_integratePos(m, row, dv, 1.0)
    # Prior weight 0: the prior target is the wrong start, so only markers should decide.
    fit = fit_ik(m, _markers(m, truth), NAMES, start, prior_weight=0.0)
    observed = [m.jnt_qposadr[m.joint(f"{j}_{a}").id] for _, p, j in TREE[1:]
                if j not in _balls(m) and not j.endswith("wrist") for a in "xyz"]  # fmt: skip
    assert np.max(fit.marker_rms) < 1e-6
    assert np.max(np.abs(fit.qpos[:, observed] - truth[:, observed])) < 1e-4
    for j in _balls(m):
        adr = m.joint(j).qposadr[0]
        dots = np.abs(np.sum(fit.qpos[:, adr : adr + 4] * truth[:, adr : adr + 4], axis=1))
        assert np.allclose(dots, 1.0, atol=1e-6)
    assert np.allclose(fit.qpos[:, :3], truth[:, :3], atol=1e-6)


def test_ik_skips_missing_markers() -> None:
    m = _model()
    truth = _random_qpos(m, 2, seed=5)
    mk = _markers(m, truth)
    mk[:, 0] = np.nan  # one pelvis marker missing; two remain plus the rest of the body
    fit = fit_ik(m, mk, NAMES, truth + 0.0, prior_weight=0.0)
    assert np.isfinite(fit.qpos).all()
    assert np.max(fit.marker_rms) < 1e-6


def test_joint_prior_holds_only_the_named_joints() -> None:
    # Both wrists start 0.3 rad off. A heavy prior on the right wrist keeps it at its start
    # (the prior target); the left wrist, without one, still moves to what its marker shows.
    m = _model()
    truth = _random_qpos(m, 3, seed=7)
    start = truth.copy()

    def adr(side):
        return [m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name.startswith(side)]

    right, left = adr("r_wrist"), adr("l_wrist")
    start[:, right + left] += 0.3
    fit = fit_ik(m, _markers(m, truth), NAMES, start, prior_weight=0.0,
                 joint_prior={"r_wrist": 1e3})  # fmt: skip
    assert np.allclose(fit.qpos[:, right], start[:, right], atol=1e-3)
    moved = np.abs(fit.qpos[:, left] - start[:, left]).max()
    assert moved > 0.1
