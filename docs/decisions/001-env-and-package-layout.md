# 001: Python environment, package layout and world axes

Date: 2026-10-10. Status: accepted (axes confirmed by the user 2026-10-10).

## Context

M0 needs one command that installs and tests a fresh clone on an Apple Silicon Mac with no
NVIDIA GPU. Heavy jobs will run later on a Google Cloud GPU VM, so the environment must be
reproducible on Linux too. The brief's layout puts source in `packages/` with subpackages
named `datasets`, `sim`, `viewer` and so on. The design fixes the origin (baseline centre
mark) and z up, but not the horizontal axes.

## Options

- Environment: plain venv + pip, conda, or uv with a lockfile.
- Imports: make each folder in `packages/` a top-level package, or import all of `packages/`
  under one name.
- Horizontal axes: +y toward the net, or +x toward the net.

## Choice

- uv with a committed `uv.lock`, Python pinned to 3.11 in `.python-version`. Dependencies are
  added per milestone, not up front (M0: numpy, plus pytest and ruff for dev).
- `packages/` is imported as `secondserve` through a setuptools `package-dir` mapping:
  `from secondserve.datasets import ...`.
- World frame: origin at the baseline centre mark, +y along the centre line toward the net,
  +z up, +x = y × z (right-handed). Metres, seconds, radians.

## Why

- uv installs Python itself, resolves fast and gives the same lockfile on macOS and the
  Linux VM. 3.11 is the version research code (ProtoMotions, perception models) most often
  supports.
- Top-level `datasets` would clash with Hugging Face `datasets`, which perception models
  may pull in. One namespace avoids that while keeping the folder layout from the brief.
- +y toward the net matches the usual "forward is y" convention in sports biomechanics. Any
  choice works if it is fixed once; confirmed by the user before any loader
  existed.
