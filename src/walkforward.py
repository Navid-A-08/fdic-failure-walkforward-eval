"""Expanding-window origins, score panels, and matured-horizon filters."""

from __future__ import annotations

from typing import Iterator

import pandas as pd

from src.features import eligible_mask
from src.labels import attach_labels, normalize_cert_series
from src.protocol import (
    FIRST_FINANCIALS_REPDTE,
    FIRST_ORIGIN_DATE,
    HEADLINE_LAG_DAYS,
    HORIZON_DAYS,
)
from src.timing import (
    era_label,
    origin_is_confirmatory,
    parse_date,
    parse_date_series,
    training_outcome_matured,
)


def quarter_ends_from(financials: pd.DataFrame, lag_days: int) -> pd.DatetimeIndex:
    dates = parse_date_series(financials["REPDTE"]).dropna().drop_duplicates().sort_values()
    start = pd.Timestamp(FIRST_FINANCIALS_REPDTE)
    dates = dates[dates >= start]
    return pd.DatetimeIndex(dates)


def origin_for_quarter(repdte: pd.Timestamp, lag_days: int) -> pd.Timestamp:
    return pd.Timestamp(repdte) + pd.Timedelta(days=int(lag_days))


def list_origins(
    financials: pd.DataFrame,
    lag_days: int = HEADLINE_LAG_DAYS,
    as_of_date=None,
    confirmatory_only: bool = False,
) -> pd.DatetimeIndex:
    """Origins on each quarter's availability date. Optionally restrict to confirmatory ones."""
    quarters = quarter_ends_from(financials, lag_days)
    origins = pd.DatetimeIndex([origin_for_quarter(q, lag_days) for q in quarters])
    # Keep origin <-> quarter alignment unique and sorted.
    order = origins.argsort()
    origins = origins[order]
    quarters = quarters[order]
    if confirmatory_only:
        if as_of_date is None:
            raise ValueError("as_of_date is required for confirmatory_only=True")
        mask = [
            origin_is_confirmatory(t, as_of_date, horizon_days=HORIZON_DAYS, first_origin=FIRST_ORIGIN_DATE)
            for t in origins
        ]
        origins = origins[mask]
    return origins


def current_quarter_map(financials: pd.DataFrame, lag_days: int) -> pd.DataFrame:
    """Map each origin T to the latest REPDTE whose availability date is <= T."""
    quarters = quarter_ends_from(financials, lag_days)
    rows = []
    for q in quarters:
        t = origin_for_quarter(q, lag_days)
        rows.append({"origin": t, "current_repdte": q, "availability_date": t})
    return pd.DataFrame(rows)


def first_failure_by_cert(failures: pd.DataFrame) -> pd.Series:
    events = failures.loc[failures["RESTYPE"] == "Failure", ["CERT", "FAILDATE"]].dropna()
    events = events.sort_values(["CERT", "FAILDATE"]).drop_duplicates("CERT", keep="first")
    return events.set_index("CERT")["FAILDATE"]


def build_origin_panel(
    financials: pd.DataFrame,
    failures: pd.DataFrame,
    lag_days: int = HEADLINE_LAG_DAYS,
    as_of_date=None,
) -> pd.DataFrame:
    """Build the long bank-origin panel, including pre-2001 rows as training history.

    At origin T, score only banks with a report at the current available quarter Q*(T)
    that satisfy REPDTE < FAILDATE and FAILDATE > T (still active). Because origins
    fall on each quarter's availability date, that report is the row with
    REPDTE = T - lag, so the panel is a vectorized transformation of the financials.
    """
    fin = financials.copy()
    fin["CERT"] = normalize_cert_series(fin["CERT"])
    fin["REPDTE"] = parse_date_series(fin["REPDTE"])
    fin = fin.loc[fin["CERT"].notna() & fin["REPDTE"].notna()].copy()
    fin = fin.loc[fin["REPDTE"] >= pd.Timestamp(FIRST_FINANCIALS_REPDTE)].copy()
    if fin.empty:
        return pd.DataFrame()

    fin = fin.loc[eligible_mask(fin)].copy()
    fin["origin"] = fin["REPDTE"] + pd.Timedelta(days=int(lag_days))
    fin["current_repdte"] = fin["REPDTE"]
    fin["availability_date"] = fin["origin"]

    fail_map = first_failure_by_cert(failures)
    fail_dates = pd.DataFrame(
        {"CERT": fail_map.index.astype(str), "first_failure_date": pd.to_datetime(fail_map.values)}
    )
    fin = fin.merge(fail_dates, on="CERT", how="left")
    # Hard constraint: never use REPDTE >= FAILDATE.
    usable = fin["first_failure_date"].isna() | (fin["REPDTE"] < fin["first_failure_date"])
    fin = fin.loc[usable]
    # Still active at T: FAILDATE missing or strictly after T.
    active = fin["first_failure_date"].isna() | (fin["first_failure_date"] > fin["origin"])
    panel = fin.loc[active].copy()
    if panel.empty:
        return pd.DataFrame()

    panel = attach_labels(panel, failures, origin_col="origin", horizon_days=HORIZON_DAYS)
    panel["era"] = [era_label(t) for t in panel["origin"]]
    if as_of_date is None:
        panel["is_confirmatory"] = False
    else:
        panel["is_confirmatory"] = [
            origin_is_confirmatory(t, as_of_date) for t in panel["origin"]
        ]
    panel["window_matured_by_as_of"] = panel["is_confirmatory"]
    return panel


def training_mask_for_origin(origins: pd.Series, origin: pd.Timestamp) -> pd.Series:
    t = pd.to_datetime(origins)
    cutoff = pd.Timestamp(origin)
    return (t < cutoff) & ((t + pd.Timedelta(days=HORIZON_DAYS)) <= cutoff)


def iter_walkforward_splits(
    panel: pd.DataFrame,
    as_of_date,
    first_score_origin=FIRST_ORIGIN_DATE,
) -> Iterator[tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame, bool]]:
    """Yield (origin, train, score, is_confirmatory) for each origin on or after 2001."""
    first = parse_date(first_score_origin)
    origins = pd.DatetimeIndex(sorted(panel["origin"].dropna().unique()))
    score_origins = [t for t in origins if t >= first]
    for origin in score_origins:
        train = panel.loc[training_mask_for_origin(panel["origin"], origin)].copy()
        score = panel.loc[panel["origin"] == origin].copy()
        confirmatory = origin_is_confirmatory(origin, as_of_date)
        yield origin, train, score, confirmatory
