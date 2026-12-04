"""Pytest configuration and shared fixtures for gdft PySCF oracle tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
COMMON_DIR = TESTS_DIR / "common"
ROOT = TESTS_DIR.parent

if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--g16",
        action="store",
        default=None,
        help="Path to the compiled gdft g16 binary (default: build/g16 or $GDFT_G16).",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: marks heavy or large-molecule PySCF oracle tests (deselect with -m 'not slow')",
    )


@pytest.fixture(scope="session")
def g16_bin(request: pytest.FixtureRequest) -> str:
    cli_path = request.config.getoption("--g16")
    raw = cli_path or os.environ.get("GDFT_G16") or str(ROOT / "build" / "g16")
    path = Path(raw).resolve()
    assert path.exists(), f"g16 binary not found: {path} (build with cmake first)"
    return str(path)
