from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from secondserve.mesh import BONES, SMPLX_DIR, J, Smplx, global_rotations, rest_frames

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(
        not (SMPLX_DIR / "SMPLX_NEUTRAL.npz").exists(), reason="SMPL-X model not downloaded (gated)"
    ),  # fmt: skip
]


@pytest.fixture(scope="module")
def smplx() -> Smplx:
    return Smplx.load()


def test_rest_pose_reproduces_the_template(smplx: Smplx) -> None:
    betas = np.zeros(smplx.shapedirs.shape[2])
    glob = np.broadcast_to(np.eye(3), (55, 3, 3)).copy()
    root = smplx.rest_joints(betas)[0]
    v, joints = smplx.pose(betas, glob, root)
    assert np.allclose(v, smplx.v_template, atol=1e-9)
    assert np.allclose(joints, smplx.rest_joints(betas), atol=1e-9)


def test_segments_turned_together_turn_the_whole_body_rigidly(smplx: Smplx) -> None:
    """If every segment of ours is the rest frame turned by Q, every mapped bone's global
    rotation is Q and the mesh is the rest mesh turned by Q. Pose correctives are switched
    off: the relaxed fingers' correctives also nudge a few wrist vertices (about 1 mm)."""
    smplx = replace(smplx, posedirs=np.zeros_like(smplx.posedirs))
    betas = np.array([1.0, -0.5, 0.2, 0.0])
    Q = Rotation.from_rotvec([0.3, -1.1, 0.7]).as_matrix()
    rest = rest_frames(smplx, betas)
    glob = global_rotations(smplx, rest, {s: Q @ rest[s] for s in BONES})
    for _, (joint, _, _) in BONES.items():
        assert np.allclose(glob[J[joint]], Q, atol=1e-9)
    jr = smplx.rest_joints(betas)
    v, _ = smplx.pose(betas, glob, root=np.array([1.0, 2.0, 0.9]))
    hands = smplx.weights[:, 25:].sum(axis=1) < 1e-6  # fingers keep their relaxed curl
    expected = (smplx.v_template + smplx.shapedirs @ betas - jr[0]) @ Q.T + [1.0, 2.0, 0.9]
    assert np.allclose(v[hands], expected[hands], atol=1e-9)
