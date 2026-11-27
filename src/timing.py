"""Availability dates, horizons, confirmatory filters, and era labels."""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional, Union

import pandas as pd

from src.protocol import (
    ERA_BOUNDS,
    FIRST_ORIGIN_DATE,
    HEADLINE_LAG_DAYS,
    HORIZON_DAYS,
    ROBUSTNESS_LAG_DAYS,
)

DateLike = Union[date, datetime, pd.Timestamp, str, None]


def parse_date(value: DateLike) -> pd.Timestamp:
    """Parse an official date-like value to a normalized pandas Timestamp."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NaT
    if isinstance(value, pd.Timestamp):
        return pd.NaT if pd.isna(value) else value.normalize()
    if isinstance(value, datetime):
        return pd.Timestamp(value).normalize()
    if isinstance(value, date):
        return pd.Timestamp(value)
    if pd.isna(value):
        return pd.NaT
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "nat", "none", "null"}:
        return pd.NaT
    # Common official formats: YYYY-MM-DD, YYYYMMDD, M/D/YYYY, ISO datetime.
    for fmt in (
        "%Y-%m-%d",
        "%Y%m%d",
        "%m/%d/%Y",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return pd.Timestamp(datetime.strptime(text[:26].replace("Z", ""), fmt)).normalize()
        except ValueError:
            continue
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return pd.NaT
    return parsed.normalize()


def parse_date_series(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values.map(parse_date), errors="coerce").dt.normalize()


def availability_date(
    repdte: DateLike,
    lag_days: int = HEADLINE_LAG_DAYS,
) -> pd.Timestamp:
    """Return REPDTE + lag_days calendar days."""
    if lag_days not in (HEADLINE_LAG_DAYS, ROBUSTNESS_LAG_DAYS) and lag_days < 0:
        raise ValueError(f"lag_days must be a non-negative calendar lag, got {lag_days}")
    start = parse_date(repdte)
    if pd.isna(start):
        return pd.NaT
    return start + pd.Timedelta(days=int(lag_days))


def outcome_window_end(origin: DateLike, horizon_days: int = HORIZON_DAYS) -> pd.Timestamp:
    start = parse_date(origin)
    if pd.isna(start):
        return pd.NaT
    return start + pd.Timedelta(days=int(horizon_days))


def is_available_at_origin(availability: DateLike, origin: DateLike) -> bool:
    avail = parse_date(availability)
    origin_ts = parse_date(origin)
    if pd.isna(avail) or pd.isna(origin_ts):
        return False
    return avail <= origin_ts


def is_report_usable(repdte: DateLike, faildate: DateLike) -> bool:
    """A report is unusable if REPDTE is on or after FAILDATE. Missing FAILDATE is allowed."""
    report = parse_date(repdte)
    if pd.isna(report):
        return False
    fail = parse_date(faildate)
    if pd.isna(fail):
        return True
    return report < fail


def training_outcome_matured(
    origin_prime: DateLike,
    training_cutoff: DateLike,
    horizon_days: int = HORIZON_DAYS,
) -> bool:
    """True if T' < T and T' + horizon <= T."""
    t_prime = parse_date(origin_prime)
    cutoff = parse_date(training_cutoff)
    if pd.isna(t_prime) or pd.isna(cutoff):
        return False
    if not (t_prime < cutoff):
        return False
    return outcome_window_end(t_prime, horizon_days) <= cutoff


def origin_is_confirmatory(
    origin: DateLike,
    as_of_date: DateLike,
    horizon_days: int = HORIZON_DAYS,
    first_origin: DateLike = FIRST_ORIGIN_DATE,
) -> bool:
    t = parse_date(origin)
    as_of = parse_date(as_of_date)
    start = parse_date(first_origin)
    if pd.isna(t) or pd.isna(as_of):
        return False
    if not pd.isna(start) and t < start:
        return False
    return outcome_window_end(t, horizon_days) <= as_of


def era_label(origin: DateLike) -> Optional[str]:
    t = parse_date(origin)
    if pd.isna(t):
        return None
    d = t.date()
    for name, start, end in ERA_BOUNDS:
        if start is not None and d < start:
            continue
        if end is not None and d >= end:
            continue
        return name
    return None


def add_availability(frame: pd.DataFrame, lag_days: int, repdte_col: str = "REPDTE") -> pd.DataFrame:
    out = frame.copy()
    out["availability_date"] = parse_date_series(out[repdte_col]) + pd.Timedelta(days=int(lag_days))
    return out
