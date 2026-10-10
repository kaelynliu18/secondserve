"""Driveline loader: a synthetic C3D with known answers, plus checks on the real files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from secondserve.datasets import driveline

PELVIS = ("LASI", "RASI", "LPSI", "RPSI")


def _write_c3d(path: Path, labels: list[str], xyz_mm: np.ndarray, rate: float) -> None:
    import ezc3d

    c = ezc3d.c3d()
    c["parameters"]["POINT"]["RATE"]["value"] = [rate]
    c["parameters"]["POINT"]["LABELS"]["value"] = tuple(labels)
    c["parameters"]["POINT"]["UNITS"]["value"] = ["mm"]
    pts = np.ones((4, len(labels), xyz_mm.shape[-1]))
    pts[:3] = xyz_mm
    c["data"]["points"] = pts
    c.write(str(path))


def test_c3d_markers_selected_by_name_and_scaled(tmp_path: Path) -> None:
    labels = list(reversed(driveline.MARKERS)) + ["LIC"]  # shuffled order plus an extra
    t = 5
    xyz = np.zeros((3, len(labels), t))
    for j, name in enumerate(labels):
        xyz[:, j, :] = (driveline.MARKERS.index(name) if name in driveline.MARKERS else 99) * 10.0
    _write_c3d(tmp_path / "x.c3d", labels, xyz, 360.0)
    out, rate = driveline.read_c3d_markers(tmp_path / "x.c3d")
    assert rate == 360.0
    assert out.shape == (t, 45, 3)
    for i in range(45):
        assert np.allclose(out[:, i], i * 0.01)  # mm -> m, MARKERS order


def test_label_prefixes_are_stripped() -> None:
    assert driveline.normalise_label("Skeleton_001_RFIN") == "RFIN"
    assert driveline.normalise_label("subject:RFIN ") == "RFIN"
    assert driveline.normalise_label("RFIN") == "RFIN"


def test_missing_marker_is_an_error(tmp_path: Path) -> None:
    labels = driveline.MARKERS[:-1]
    _write_c3d(tmp_path / "x.c3d", labels, np.zeros((3, len(labels), 3)), 360.0)
    with pytest.raises(ValueError, match="missing markers"):
        driveline.read_c3d_markers(tmp_path / "x.c3d")


def test_links_use_known_markers() -> None:
    assert len(set(driveline.MARKERS)) == 45
    assert all(a in driveline.MARKERS and b in driveline.MARKERS for a, b in driveline.LINKS)


@pytest.mark.data
def test_every_pitch_loads_with_world_axes(driveline_index) -> None:
    assert len(driveline_index) == 411
    for row in driveline_index.itertuples():
        p = driveline.load_pitch(row)
        assert p.markers.shape[1:] == (45, 3)
        assert np.isnan(p.markers).mean() < 0.01
        # Metres and z up: head near standing height early in the motion, toes near floor.
        head = np.nanmean(p.markers[:20, [driveline.MARKERS.index(m) for m in ("LFHD", "RFHD")], 2])
        assert 0.75 * p.height_m < head < 1.05 * p.height_m, p.session_pitch
        # Throw goes toward +y: up to peak hand speed the stride carries the pelvis
        # within 45 degrees of +y (all 411 pitches are within 30; a swapped or flipped
        # axis would give 90 or 180), and the hand moves toward +y at its peak speed.
        fin = p.marker("RFIN" if p.throws == "R" else "LFIN")
        v = np.gradient(fin, 1 / p.rate_hz, axis=0)
        k = int(np.nanargmax(np.linalg.norm(v, axis=1)))
        pelvis = np.nanmean(p.markers[:, [driveline.MARKERS.index(m) for m in PELVIS]], axis=1)
        travel = pelvis[k] - pelvis[0]
        assert travel[1] > 0.5, (p.session_pitch, travel)
        assert abs(np.degrees(np.arctan2(travel[0], travel[1]))) < 45, (p.session_pitch, travel)
        assert v[k, 1] > 0, p.session_pitch
        assert 30.0 < p.pitch_speed_mps < 45.0
