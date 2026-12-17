"""Shared pytest fixtures (session-scoped so the heavy frames are built once)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def raw_df():
    from src.data_loader import load_raw_dataset

    return load_raw_dataset()


@pytest.fixture(scope="session")
def clean_and_report(raw_df):
    from src.preprocessing import sanitize

    return sanitize(raw_df, write_report=False)
