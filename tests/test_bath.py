"""Bath serve loader: synthetic conversion tests, plus checks on the real files."""

from __future__ import annotations

import numpy as np
import pytest

from secondserve.datasets import bath


def test_convert_raw_known_answer() -> None:
    raw = np.zeros((75, 3, 4))
    raw[0, :, :] = np.array([1000.0, 2000.0, 3000.0])[:, None]  # lab mm, every frame
    out = bath.convert_raw(raw)
    assert out.shape == (4, 75, 3)
    assert np.allclose(out[:, 0], [-2.0, 1.0, 3.0])  # world m: x=-lab y, y=lab x, z=lab z


def test_convert_raw_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="expected"):
        bath.convert_raw(np.zeros((74, 3, 10)))


def test_segments_cover_every_marker_once() -> None:
    idx = sorted(i for v in bath.SEGMENTS.values() for i in v)
    assert idx == list(range(bath.N_MARKERS))
    names = set(bath.SEGMENTS)
    assert all(a in names and b in names for a, b in bath.LINKS)


def test_rigidity_known_answer() -> None:
    t = np.linspace(0, 1, 50)
    rigid = np.stack([np.stack([t, t, t], -1), np.stack([t + 0.1, t, t], -1)], axis=1)
    assert bath.rigidity(rigid, [0, 1]) < 1e-12
    stretch = rigid.copy()
    stretch[:, 1, 0] += 0.02 * np.sin(2 * np.pi * t)
    assert bath.rigidity(stretch, [0, 1]) > 0.005


@pytest.mark.data
def test_every_trial_loads(bath_serves) -> None:
    assert len(bath_serves) == 42
    for s in bath_serves:
        assert s.markers.shape == (bath.N_FRAMES, bath.N_MARKERS, 3)
        assert np.isfinite(s.markers).all()
    unlabelled = [s.trial_id for s in bath_serves if s.outcome is None]
    assert unlabelled == [115]
    assert {s.outcome for s in bath_serves} == {"In", "Out", "Net", None}


@pytest.mark.data
def test_units_are_metres_and_z_is_up(bath_serves) -> None:
    for s in bath_serves:
        head = s.segment_centroid("head")[0, 2]
        feet = s.markers[0, bath.SEGMENTS["hit_foot"] + bath.SEGMENTS["free_foot"], 2]
        assert 1.4 < head < 2.0, s.trial_id  # standing head height in metres
        assert (feet > 0).all() and (feet < 0.2).all(), s.trial_id


@pytest.mark.data
def test_serve_goes_toward_world_plus_y(bath_serves) -> None:
    for s in bath_serves:
        if not s.has_swing:
            continue
        c = s.segment_centroid("racket")
        v = (c[s.contact_frame + 1] - c[s.contact_frame - 1]) * s.rate_hz / 2
        assert v[1] > 10.0 and v[1] > abs(v[0]), (s.trial_id, v)
        # Contact is overhead: racket above the head.
        assert c[s.contact_frame, 2] > s.segment_centroid("head")[s.contact_frame, 2]


@pytest.mark.data
def test_right_handed_hitter(bath_serves) -> None:
    # At contact the server faces +y, so their right side is +x: the hitting shoulder
    # should be further toward +x than the free shoulder.
    for s in bath_serves:
        if s.has_swing:
            k = s.contact_frame
            hit = s.segment_centroid("hit_shoulder")[k]
            free = s.segment_centroid("free_shoulder")[k]
            assert hit[0] > free[0], s.trial_id


@pytest.mark.data
def test_inferred_segments_are_rigid(bath_serves) -> None:
    # Guard on the inferred marker map. 15 mm allows soft-tissue movement; a wrong
    # assignment gives several centimetres. The racket is checked by `racket_ok`.
    for s in bath_serves:
        for name, idx in bath.SEGMENTS.items():
            if len(idx) > 1 and name != "racket":
                assert bath.rigidity(s.markers, idx) < 0.015, (s.trial_id, name)


@pytest.mark.data
def test_flagged_trials(bath_serves) -> None:
    assert [s.trial_id for s in bath_serves if not s.has_swing] == [86, 95]
    assert [s.trial_id for s in bath_serves if not s.racket_ok] == [1, 6, 50]
