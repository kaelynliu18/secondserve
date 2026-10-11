"""Functional joint centres from rigid marker clusters (no anatomical landmarks needed).

- `cluster_poses`: per-frame rigid pose of a marker cluster (Kabsch / SVD fit of the
  cluster's reference shape).
- `score_centre`: SCoRE (Ehrig et al. 2006): the point fixed in both segments' frames,
  by linear least squares. For a hinge the point is only defined up to the hinge axis;
  a small ridge pulls it toward a prior point (default: midway between the clusters).
- `sphere_centre`: centre of the sphere a single marker moves on in a parent frame.

All positions are world frame, metres.
"""

from __future__ import annotations

import numpy as np


def cluster_poses(
    points: np.ndarray, ref: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rigid pose of a cluster in every frame.

    points: (T, K, 3), K >= 3 markers. ref: (K, 3) reference shape in the cluster's local
    frame; default is the median shape over time, centred on its centroid.
    Returns R (T, 3, 3) local->world, t (T, 3) local origin in world, and ref (K, 3).
    """
    if ref is None:
        c = points - points.mean(axis=1, keepdims=True)
        # Median shape in the frame-0 orientation, aligned per frame first.
        base = c[0]
        aligned = np.stack([_kabsch(base, ci)[0].T @ ci.T for ci in c]).transpose(0, 2, 1)
        ref = np.median(aligned, axis=0)
        ref -= ref.mean(axis=0)
    R = np.zeros((len(points), 3, 3))
    t = np.zeros((len(points), 3))
    for i, p in enumerate(points):
        R[i], t[i] = _kabsch(ref, p)
    return R, t, ref


def _kabsch(local: np.ndarray, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimising |R local + t - world|^2 (K, 3 each)."""
    lc, wc = local.mean(axis=0), world.mean(axis=0)
    H = (local - lc).T @ (world - wc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, wc - R @ lc


def score_centre(
    RA: np.ndarray, tA: np.ndarray, RB: np.ndarray, tB: np.ndarray,
    prior: np.ndarray | None = None, ridge: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float]:  # fmt: skip
    """SCoRE joint centre between segments A and B.

    RA, tA, RB, tB: (T, 3, 3) and (T, 3) segment poses (local -> world).
    prior: (T, 3) world trajectory the centre is pulled toward along poorly observed
        directions, such as a hinge axis (default: midpoint of the two origins per frame).
    Returns (cA, cB, rms): the centre in A's and B's local frames, and the RMS distance
    between the two world-frame estimates (metres), a quality measure.
    """
    T = len(RA)
    A = np.concatenate([RA, -RB], axis=2).reshape(T * 3, 6)
    b = (tB - tA).reshape(T * 3)
    if prior is None:
        prior = 0.5 * (tA + tB)
    pA = np.einsum("tji,tj->ti", RA, prior - tA).mean(axis=0)
    pB = np.einsum("tji,tj->ti", RB, prior - tB).mean(axis=0)
    p0 = np.concatenate([pA, pB])
    lam = ridge * np.trace(A.T @ A) / 6
    x = np.linalg.solve(A.T @ A + lam * np.eye(6), A.T @ b + lam * p0)
    cA, cB = x[:3], x[3:]
    wA = np.einsum("tij,j->ti", RA, cA) + tA
    wB = np.einsum("tij,j->ti", RB, cB) + tB
    return cA, cB, float(np.sqrt(np.mean(np.sum((wA - wB) ** 2, axis=1))))


def sphere_centre(
    R: np.ndarray, t: np.ndarray, marker: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Centre (in the parent's local frame) of the sphere a marker moves on.

    R, t: (T, 3, 3), (T, 3) parent poses. marker: (T, 3) world positions.
    Returns (centre_local, radius, rms_residual) with lengths in metres.
    """
    local = np.einsum("tji,tj->ti", R, marker - t)
    # |p - c|^2 = r^2  ->  2 p.c + (r^2 - |c|^2) = |p|^2, linear in (c, k).
    A = np.column_stack([2 * local, np.ones(len(local))])
    b = np.sum(local**2, axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    r = float(np.sqrt(sol[3] + c @ c))
    resid = np.linalg.norm(local - c, axis=1) - r
    return c, r, float(np.sqrt(np.mean(resid**2)))


def functional_axis(RA: np.ndarray, RB: np.ndarray, ref_frame: int = 0) -> tuple[np.ndarray, float]:
    """Dominant rotation axis of segment B relative to segment A (a hinge's axis).

    RA, RB: (T, 3, 3) segment orientations (local -> world). For a hinge, rel_t = RA^T RB
    = Rot(axis_A, theta_t) rel_0, so rel_t rel_0^T is a rotation about the axis expressed
    in A's frame; the axis is the principal direction of those rotation vectors.
    Returns (unit axis in A's local frame, fraction of rotation variance along it).
    """
    from scipy.spatial.transform import Rotation

    rel = np.einsum("tji,tjk->tik", RA, RB)
    delta = np.einsum("tij,kj->tik", rel, rel[ref_frame])
    w = Rotation.from_matrix(delta).as_rotvec()
    _, s, Vt = np.linalg.svd(w, full_matrices=False)
    axis = Vt[0]
    return axis / np.linalg.norm(axis), float(s[0] ** 2 / np.sum(s**2))
