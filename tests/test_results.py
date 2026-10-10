"""Tests for the scoreboard generator."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from secondserve import results as res

FIXTURES = Path(__file__).parent / "fixtures" / "results"


def _copy_fixture(tmp_path: Path, name: str) -> Path:
    shutil.copy(FIXTURES / name, tmp_path / name)
    return tmp_path


def test_empty_scoreboard_lists_every_row_as_not_measured(tmp_path: Path) -> None:
    text = res.render_markdown(res.load_results(tmp_path))
    for row, name in res.ROWS.items():
        assert f"| {row} | {name} | | | {res.NOT_MEASURED} |" in text
    assert text.count(res.NOT_MEASURED) == len(res.ROWS) == 9


def test_result_fills_its_row_only(tmp_path: Path) -> None:
    _copy_fixture(tmp_path, "valid_row3.json")
    text = res.render_markdown(res.load_results(tmp_path))
    row3 = [line for line in text.splitlines() if line.startswith("| 3 |")]
    assert len(row3) == 1
    assert "throw speed error" in row3[0]
    assert "2.5 m/s" in row3[0]
    assert "abc1234" in row3[0]
    assert res.NOT_MEASURED not in row3[0]
    assert text.count(res.NOT_MEASURED) == len(res.ROWS) - 1


def test_dirty_result_is_marked(tmp_path: Path) -> None:
    _copy_fixture(tmp_path, "valid_row3.json")
    data = json.loads((tmp_path / "valid_row3.json").read_text())
    data["dirty"] = True
    (tmp_path / "valid_row3.json").write_text(json.dumps(data))
    text = res.render_markdown(res.load_results(tmp_path))
    assert "abc1234 (dirty)" in text


def test_render_is_deterministic(tmp_path: Path) -> None:
    _copy_fixture(tmp_path, "valid_row3.json")
    first = res.render_markdown(res.load_results(tmp_path))
    second = res.render_markdown(res.load_results(tmp_path))
    assert first == second


@pytest.mark.parametrize(
    "change, message",
    [
        ({"row": 10}, "row must be one of"),
        ({"row": True}, "row must be one of"),
        ({"value": "fast"}, "finite number"),
        ({"value": float("nan")}, "finite number"),
        ({"date": "10/10/2026"}, "YYYY-MM-DD"),
        ({"dirty": "no"}, "true or false"),
        ({"commit": ""}, "must not be empty"),
        ({"extra": 1}, "unknown fields"),
    ],
)
def test_malformed_result_is_rejected(change: dict, message: str) -> None:
    data = json.loads((FIXTURES / "valid_row3.json").read_text())
    data.update(change)
    with pytest.raises(ValueError, match=message):
        res.parse_result(data)


def test_missing_field_is_rejected() -> None:
    data = json.loads((FIXTURES / "valid_row3.json").read_text())
    del data["unit"]
    with pytest.raises(ValueError, match="missing fields"):
        res.parse_result(data)


def test_invalid_json_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "broken.json").write_text("{not json")
    with pytest.raises(ValueError, match="invalid JSON"):
        res.load_results(tmp_path)


def test_duplicate_cell_is_rejected(tmp_path: Path) -> None:
    _copy_fixture(tmp_path, "valid_row3.json")
    shutil.copy(FIXTURES / "valid_row3.json", tmp_path / "copy.json")
    with pytest.raises(ValueError, match="duplicates"):
        res.load_results(tmp_path)


def test_write_result_records_git_state(tmp_path: Path) -> None:
    path = res.write_result(6, "sign accuracy", "synthetic", 0.5, "fraction", results_dir=tmp_path)
    data = json.loads(path.read_text())
    commit, dirty = res.git_state()
    assert data["commit"] == commit
    assert data["dirty"] == dirty
    assert path.name == "row6_sign-accuracy_synthetic.json"
    assert res.load_results(tmp_path)[0].value == 0.5


def test_committed_results_md_is_current() -> None:
    expected = res.render_markdown(res.load_results())
    assert res.RESULTS_MD.read_text() == expected, "RESULTS.md is stale: run `make results`"
