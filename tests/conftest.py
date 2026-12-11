"""Pytest configuration and shared fixtures for fast gdft unit tests."""

from __future__ import annotations

import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
