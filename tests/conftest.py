"""Shared pytest fixtures. Tests marked `data` skip when the public data is not downloaded."""

from __future__ import annotations

import pytest

from secondserve.datasets import bath, driveline


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "data: needs a downloaded dataset under data/")


def _skip_unless(path, name: str):
    if not path.exists():
        pytest.skip(f"{name} not downloaded (see docs/datasets.md)")


@pytest.fixture(scope="session")
def bath_serves() -> list[bath.BathServe]:
    _skip_unless(bath.DEFAULT_ROOT / "Data Labels.xlsx", "Bath serve dataset")
    return bath.load_all()


@pytest.fixture(scope="session")
def driveline_index():
    _skip_unless(driveline.DEFAULT_ROOT / "c3d" / "c3d", "Driveline pitching C3Ds")
    return driveline.load_index()
