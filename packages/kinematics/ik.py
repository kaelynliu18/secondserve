"""Whole-body inverse kinematics: fit all joint angles to all markers at once.

Each marker is a site fixed in its segment (a "virtual marker"), placed at the median of
its position in that segment's frame over the trial. Per frame, damped least squares on
MuJoCo site Jacobians (Levenberg-Marquardt: steps that raise the cost are rejected and
damped harder) minimises the squared marker error, with a weak prior that pulls
each hinge toward a starting solution (the direct per-segment estimate). The prior only
matters for rotations the markers cannot see, such as twist of a hand with one marker.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from secondserve.athlete.segments import SegmentPoses


def virtual_markers(
    markers: np.ndarray, names: list[str], assignment: dict[str, str], poses: SegmentPoses
) -> dict[str, list[tuple[str, np.ndarray]]]:
    """Segment -> [(marker, (3,) median position in the segment frame, metres)].

    markers: (T, M, 3) world frame, metres, in `names` order. assignment: marker -> segment.
    """
    out: dict[str, list[tuple[str, np.ndarray]]] = {}
    for marker, seg in assignment.items():
        world = markers[:, names.index(marker)] - poses.origin[seg]
        local = np.einsum("tji,tj->ti", poses.rot[seg], world)
        out.setdefault(seg, []).append((marker, np.nanmedian(local, axis=0)))
    return out


@dataclass
class IKResult:
    """qpos: (T, nq). marker_rms: (T,) RMS marker error per frame, metres.
    per_marker_rms: marker -> RMS error over the trial, metres."""

    qpos: np.ndarray
    marker_rms: np.ndarray
    per_marker_rms: dict[str, float]


def fit_ik(
    model: mujoco.MjModel,
    markers: np.ndarray,
    names: list[str],
    qpos_init: np.ndarray,
    prior_weight: float = 0.01,
    damping: float = 1e-3,
    max_iter: int = 20,
    tol: float = 1e-7,
    weights: dict[str, float] | None = None,
    joint_prior: dict[str, float] | None = None,
) -> IKResult:
    """Fit qpos frame by frame to markers that have a site `m_<name>` in `model`.

    markers: (T, M, 3) world frame, metres; NaN markers are skipped in that frame.
    qpos_init: (T, nq) starting solution and prior target for the hinges.
    prior_weight: metres of marker error equivalent to 1 rad of hinge deviation.
    weights: marker -> weight (default 1). Rigid, outcome-defining markers (the racket)
        can be weighted up so soft-tissue markers absorb the misfit instead.
    joint_prior: joint-name prefix -> prior weight replacing `prior_weight` for those
        hinges (e.g. the wrist, whose markers sit too close to it to hold it).
    """
    data = mujoco.MjData(model)
    used = [n for n in names if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"m_{n}") >= 0]
    site_ids = [model.site(f"m_{n}").id for n in used]
    cols = [names.index(n) for n in used]
    w_mk = np.array([(weights or {}).get(n, 1.0) for n in used])
    hinge_dofs = np.array(
        [model.jnt_dofadr[j] for j in range(model.njnt) if model.jnt_type[j] == 3]
    )
    hinge_qpos = np.array(
        [model.jnt_qposadr[j] for j in range(model.njnt) if model.jnt_type[j] == 3]
    )
    w_prior = np.full(len(hinge_dofs), prior_weight)
    hinges = [j for j in range(model.njnt) if model.jnt_type[j] == 3]
    for prefix, w in (joint_prior or {}).items():
        w_prior[[k for k, j in enumerate(hinges) if model.joint(j).name.startswith(prefix)]] = w
    T, nv = markers.shape[0], model.nv
    qpos = qpos_init.copy()
    jac = np.zeros((3, nv))
    err = np.full((T, len(used)), np.nan)

    def residual(q: np.ndarray, t: int, ok: np.ndarray, target: np.ndarray):
        """Stacked weighted marker residuals plus hinge prior rows, and their Jacobian."""
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        n = 3 * int(ok.sum())
        J = np.zeros((n + len(hinge_dofs), nv))
        r = np.zeros(n + len(hinge_dofs))
        row = 0
        for k, sid in enumerate(site_ids):
            if not ok[k]:
                continue
            mujoco.mj_jacSite(model, data, jac, None, sid)
            J[row : row + 3] = w_mk[k] * jac
            r[row : row + 3] = w_mk[k] * (data.site_xpos[sid] - target[k])
            row += 3
        J[n + np.arange(len(hinge_dofs)), hinge_dofs] = w_prior
        r[n:] = w_prior * (q[hinge_qpos] - qpos_init[t, hinge_qpos])
        return r, J

    def solve(q0: np.ndarray, t: int, ok: np.ndarray, target: np.ndarray):
        """Levenberg-Marquardt: a step is kept only if it lowers the cost."""
        q = q0.copy()
        r, J = residual(q, t, ok, target)
        cost, lam = float(r @ r), damping
        for _ in range(max_iter):
            g, H = J.T @ r, J.T @ J
            while True:
                # Marquardt scaling plus a floor, so directions the markers cannot see
                # (zero curvature) are still damped instead of taking unbounded steps.
                floor = 1e-6 * np.trace(H) / nv + 1e-12
                dq = -np.linalg.solve(H + lam * np.diag(np.diag(H) + floor), g)
                q_new = q.copy()
                mujoco.mj_integratePos(model, q_new, dq, 1.0)
                r_new, J_new = residual(q_new, t, ok, target)
                if r_new @ r_new < cost:
                    q, r, J, cost = q_new, r_new, J_new, float(r_new @ r_new)
                    lam = max(lam / 10, 1e-12)
                    break
                lam *= 10
                if lam > 1e8:
                    return q, cost
            if np.linalg.norm(dq) < tol:
                break
        return q, cost

    for t in range(T):
        target = markers[t, cols]
        ok = ~np.isnan(target).any(axis=1)
        # Start from the direct estimate; after frame 0 also from the previous solution,
        # kept if 10% better (a tie can be the same pose with a hinge wrapped by 2 pi, which
        # would break continuity). At "half the cost", Bath 60's elbow left for a worse
        # minimum for two frames (72 degrees out and back, marker RMS 19 to 27 mm).
        q, cost = solve(qpos_init[t], t, ok, target)
        if t > 0 and max_iter > 0:
            q2, cost2 = solve(qpos[t - 1], t, ok, target)
            if cost2 < 0.9 * cost and cost - cost2 > 1e-8:
                q = q2
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        err[t, ok] = np.linalg.norm(data.site_xpos[site_ids][ok] - target[ok], axis=1)
        qpos[t] = q
    seen = ~np.isnan(err)
    sq = np.where(seen, err, 0.0) ** 2
    per = {
        n: float(np.sqrt(sq[:, i].sum() / seen[:, i].sum())) if seen[:, i].any() else float("nan")
        for i, n in enumerate(used)
    }
    frame_rms = np.sqrt(sq.sum(axis=1) / np.maximum(seen.sum(axis=1), 1))
    return IKResult(qpos, frame_rms, per)
