from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from secondserve.mesh import (
    BONES,
    CLOTHES,
    SMPLX_DIR,
    J,
    Smplx,
    bend_toes,
    clothing_labels,
    clothing_offsets,
    global_rotations,
    rest_frames,
)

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


def test_clothing_regions_sit_on_the_right_body_parts(smplx: Smplx) -> None:
    lab = clothing_labels(smplx)
    dom = smplx.weights[smplx.faces].sum(axis=1).argmax(axis=1)
    regions = dict(zip(CLOTHES, range(len(CLOTHES)), strict=True))
    assert set(np.unique(lab)) == set(regions.values())
    hands = dom >= 25  # fingers
    assert (lab[hands] == regions["skin"]).all()
    assert (lab[dom == J["spine3"]] == regions["shirt"]).all()
    jr = smplx.rest_joints(np.zeros(smplx.shapedirs.shape[2]))
    centre_z = smplx.v_template[smplx.faces].mean(axis=1)[:, 2]
    seat = (dom == J["pelvis"]) & (centre_z < jr[J["pelvis"], 2])  # below the hip joints
    assert (lab[seat] == regions["shorts"]).all()
    shoes = np.isin(lab, [regions["shoes"], regions["sole"]])
    assert np.isin(dom[shoes], [J[k] for k in ("l_ankle", "r_ankle", "l_foot", "r_foot")]).all()


def test_clothes_hang_looser_toward_their_hems(smplx: Smplx) -> None:
    off = clothing_offsets(smplx, clothing_labels(smplx))
    jr = smplx.rest_joints(np.zeros(smplx.shapedirs.shape[2]))
    z = smplx.v_template[:, 2]
    shirt, shorts = off[CLOTHES.index("shirt")], off[CLOTHES.index("shorts")]
    torso = smplx.weights.argmax(axis=1) == J["spine3"]
    assert shirt[torso].min() >= 0.02 and shirt.max() <= 0.07 + 1e-9  # loose fit, 2026-10-16
    assert shorts[z < jr[J["l_hip"], 2] - 0.15].mean() > shorts[z > jr[J["l_hip"], 2]].mean()


def test_toes_bend_up_to_the_floor_and_the_heel_stays(smplx: Smplx) -> None:
    """Heel raised: both feet pitched 15 degrees toe-down about the ankle, floor at the lowest
    point of the rest of the foot (the ball). The toe bones bend to take most of the toes back
    out of the floor (measured: 25 mm in to 9 mm; the pad under the toe joint stays below,
    because a pivot at the joint cannot lift it), nothing outside the toes moves, and a floor
    below the whole body bends nothing."""
    smplx = replace(smplx, posedirs=np.zeros_like(smplx.posedirs))
    betas = np.zeros(smplx.shapedirs.shape[2])
    glob = np.broadcast_to(np.eye(3), (55, 3, 3)).copy()
    pitch = Rotation.from_rotvec(np.radians(15.0) * np.array([0.0, 1.0, 0.0])).as_matrix()
    for s in "lr":  # +y rotation turns +x (forward) toward -z: toes down
        glob[J[f"{s}_ankle"]] = glob[J[f"{s}_foot"]] = pitch
    root = smplx.rest_joints(betas)[0]
    v0, _ = smplx.pose(betas, glob, root)
    toe_w = smplx.weights[:, J["l_foot"]] + smplx.weights[:, J["r_foot"]]
    ankle_w = smplx.weights[:, J["l_ankle"]] + smplx.weights[:, J["r_ankle"]]
    floor = v0[ankle_w > 0.5, 2].min()
    sink0 = floor - v0[toe_w > 0.5, 2].min()
    assert sink0 > 0.02  # the rigid foot's toes are in the floor
    v1, _ = smplx.pose(betas, bend_toes(smplx, betas, glob, root, floor), root)
    sink1 = floor - v1[toe_w > 0.5, 2].min()
    assert sink1 < 0.01 and sink1 < 0.4 * sink0
    assert np.allclose(v1[toe_w < 1e-6], v0[toe_w < 1e-6], atol=1e-6)  # toe weights < 1e-6
    assert np.allclose(bend_toes(smplx, betas, glob, root, v0[:, 2].min() - 0.01), glob)
