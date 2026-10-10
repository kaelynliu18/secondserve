"""Whole-body inverse kinematics: fit all joint angles to all markers at once.

Each marker is a site fixed in its segment (a "virtual marker"), placed at the median of
its position in that segment's frame over the trial. Per frame, damped Gauss-Newton on
MuJoCo site Jacobians minimises the squared marker error, with a weak prior that pulls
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
    damping: float = 1e-6,
    max_iter: int = 20,
    tol: float = 1e-7,
) -> IKResult:
    """Fit qpos frame by frame to markers that have a site `m_<name>` in `model`.

    markers: (T, M, 3) world frame, metres; NaN markers are skipped in that frame.
    qpos_init: (T, nq) starting solution and prior target for the hinges.
    prior_weight: metres of marker error equivalent to 1 rad of hinge deviation.
    """
    data = mujoco.MjData(model)
    used = [n for n in names if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"m_{n}") >= 0]
    site_ids = [model.site(f"m_{n}").id for n in used]
    cols = [names.index(n) for n in used]
    hinge_dofs = np.array(
        [model.jnt_dofadr[j] for j in range(model.njnt) if model.jnt_type[j] == 3]
    )
    hinge_qpos = np.array(
        [model.jnt_qposadr[j] for j in range(model.njnt) if model.jnt_type[j] == 3]
    )
    T, nv = markers.shape[0], model.nv
    qpos = qpos_init.copy()
    jac = np.zeros((3, nv))
    err = np.full((T, len(used)), np.nan)
    w2 = prior_weight**2
    for t in range(T):
        target = markers[t, cols]
        ok = ~np.isnan(target).any(axis=1)
        q = qpos[t]
        for _ in range(max_iter):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            J = np.zeros((3 * ok.sum(), nv))
            r = np.zeros(3 * ok.sum())
            row = 0
            for k, sid in enumerate(site_ids):
                if not ok[k]:
                    continue
                mujoco.mj_jacSite(model, data, jac, None, sid)
                J[row : row + 3] = jac
                r[row : row + 3] = data.site_xpos[sid] - target[k]
                row += 3
            H = J.T @ J + damping * np.eye(nv)
            g = J.T @ r
            H[hinge_dofs, hinge_dofs] += w2
            g[hinge_dofs] += w2 * (q[hinge_qpos] - qpos_init[t, hinge_qpos])
            dq = -np.linalg.solve(H, g)
            mujoco.mj_integratePos(model, q, dq, 1.0)
            if np.linalg.norm(dq) < tol:
                break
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
