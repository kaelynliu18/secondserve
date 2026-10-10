"""Scoreboard: result records in `results/*.json` and the generated `RESULTS.md`.

Each benchmark run writes one small JSON file with `write_result`. The scoreboard
is rendered from those files by `scripts/make_results.py`; nobody edits
`RESULTS.md` by hand. Rows with no result file show "not yet measured".
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from secondserve.paths import REPO_ROOT

RESULTS_DIR = REPO_ROOT / "results"
RESULTS_MD = REPO_ROOT / "RESULTS.md"

NOT_MEASURED = "not yet measured"

# Scoreboard rows: 1 to 7 from KICKOFF.md section 6, 8 and 9 added for M3 (decision 011).
# Changing a row's meaning is a scope decision: ask before editing.
ROWS: dict[int, str] = {
    1: "Kinematics error vs ground truth, public high-speed sports dataset",
    2: "Ablation: joint-angle error with and without the physics tracker",
    3: "Simulated vs measured throw speed, Driveline pitchers (error, correlation)",
    4: "My serve: ball speed error on held-out serves",
    5: "Ranking stability across same-day captures",
    6: "Sign accuracy on known-answer technique changes",
    7: "Top-pick agreement with blind expert annotation vs generic checklist",
    8: "Simulated tracking error vs kinematic reference, public serve and pitch",
    9: "Simulated racket-head speed at contact vs kinematic reference",
}

_FIELDS = ("row", "metric", "dataset", "value", "unit", "commit", "dirty", "date", "notes")


@dataclass(frozen=True)
class Result:
    """One measured scoreboard cell.

    `value` is in `unit`; `commit` is the short git hash the run came from and
    `dirty` is True if the working tree had uncommitted changes at the time.
    """

    row: int
    metric: str
    dataset: str
    value: float
    unit: str
    commit: str
    dirty: bool
    date: str
    notes: str = ""

    @property
    def key(self) -> tuple[int, str, str]:
        return (self.row, self.metric, self.dataset)


def parse_result(data: dict, source: str = "<dict>") -> Result:
    """Validate a decoded JSON object and return a `Result`. Raises ValueError."""
    if not isinstance(data, dict):
        raise ValueError(f"{source}: expected a JSON object")
    missing = [f for f in _FIELDS if f not in data and f != "notes"]
    if missing:
        raise ValueError(f"{source}: missing fields {missing}")
    extra = sorted(set(data) - set(_FIELDS))
    if extra:
        raise ValueError(f"{source}: unknown fields {extra}")
    row = data["row"]
    if not isinstance(row, int) or isinstance(row, bool) or row not in ROWS:
        raise ValueError(f"{source}: row must be one of {sorted(ROWS)}, got {row!r}")
    value = data["value"]
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{source}: value must be a finite number, got {value!r}")
    for f in ("metric", "dataset", "unit", "commit", "date", "notes"):
        if not isinstance(data.get(f, ""), str):
            raise ValueError(f"{source}: {f} must be a string")
    for f in ("metric", "dataset", "commit"):
        if not data[f].strip():
            raise ValueError(f"{source}: {f} must not be empty")
    if not isinstance(data["dirty"], bool):
        raise ValueError(f"{source}: dirty must be true or false")
    try:
        dt.date.fromisoformat(data["date"])
    except ValueError as exc:
        raise ValueError(f"{source}: date must be YYYY-MM-DD, got {data['date']!r}") from exc
    return Result(
        row=row,
        metric=data["metric"],
        dataset=data["dataset"],
        value=float(value),
        unit=data["unit"],
        commit=data["commit"],
        dirty=data["dirty"],
        date=data["date"],
        notes=data.get("notes", ""),
    )


def load_results(results_dir: Path = RESULTS_DIR) -> list[Result]:
    """Load and validate every `*.json` in `results_dir`, sorted by row, metric, dataset.

    Raises ValueError on a malformed file or two files for the same cell.
    """
    results: dict[tuple[int, str, str], tuple[Result, str]] = {}
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}: invalid JSON: {exc}") from exc
        result = parse_result(data, path.name)
        if result.key in results:
            raise ValueError(
                f"{path.name}: duplicates {results[result.key][1]} for row {result.row}, "
                f"metric {result.metric!r}, dataset {result.dataset!r}"
            )
        results[result.key] = (result, path.name)
    return [results[k][0] for k in sorted(results)]


def _format_value(value: float) -> str:
    return f"{value:.4g}"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(results: list[Result]) -> str:
    """Render the scoreboard. Output depends only on `results`, so it is deterministic."""
    lines = [
        "# Results",
        "",
        "<!-- Generated by scripts/make_results.py from results/*.json. Do not edit by hand. -->",
        "",
        "| # | Benchmark | Dataset | Metric | Value | Commit | Date | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    by_row: dict[int, list[Result]] = {r: [] for r in ROWS}
    for result in results:
        by_row[result.row].append(result)
    for row, name in ROWS.items():
        if not by_row[row]:
            lines.append(f"| {row} | {name} | | | {NOT_MEASURED} | | | |")
            continue
        for r in by_row[row]:
            value = f"{_format_value(r.value)} {r.unit}".strip()
            commit = f"{r.commit} (dirty)" if r.dirty else r.commit
            lines.append(
                f"| {row} | {name} | {_cell(r.dataset)} | {_cell(r.metric)} | {_cell(value)} "
                f"| {commit} | {r.date} | {_cell(r.notes)} |"
            )
    return "\n".join(lines) + "\n"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def git_state() -> tuple[str, bool]:
    """Return (short commit hash, tracked inputs have uncommitted changes).

    Outputs (`results/`, `media/`, `RESULTS.md`) are not inputs and are ignored, so
    several runs in a row do not mark each other dirty.
    """
    status = _git(
        "status", "--porcelain", "--untracked-files=no", "--",
        ".", ":!results", ":!media", ":!RESULTS.md",
    )  # fmt: skip
    return _git("rev-parse", "--short", "HEAD"), bool(status)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def write_result(
    row: int,
    metric: str,
    dataset: str,
    value: float,
    unit: str,
    notes: str = "",
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Record one measured cell as `results/row<N>_<metric>_<dataset>.json`.

    The commit hash, dirty flag and today's date are filled in here, never by the
    caller, so a result cannot claim a commit it did not come from. An existing
    file for the same cell is overwritten; git keeps the history.
    """
    commit, dirty = git_state()
    record = Result(
        row=row,
        metric=metric,
        dataset=dataset,
        value=float(value),
        unit=unit,
        commit=commit,
        dirty=dirty,
        date=dt.date.today().isoformat(),
        notes=notes,
    )
    parse_result(asdict(record), "write_result")
    path = results_dir / f"row{row}_{_slug(metric)}_{_slug(dataset)}.json"
    path.write_text(json.dumps(asdict(record), indent=2) + "\n")
    return path
