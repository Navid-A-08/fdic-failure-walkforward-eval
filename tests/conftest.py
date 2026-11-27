"""Synthetic fixtures for protocol tests. These are not official FDIC extracts."""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def sample_repdte() -> pd.Timestamp:
    return pd.Timestamp("2020-12-31")
