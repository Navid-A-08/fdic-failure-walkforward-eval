"""Failure-file cleaning, CERT normalization, and outcome labels."""

from __future__ import annotations

import math
from typing import Any, Optional

import pandas as pd

from src.protocol import ASSISTANCE_RESTYPE, BANNED_FEATURE_FIELDS, HORIZON_DAYS, PRIMARY_RESTYPE
from src.timing import parse_date_series


def normalize_cert(value: Any) -> Optional[str]:
    """Canonical CERT string shared by Failures (string) and Financials (number)."""
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or not math.isfinite(value)):
        return None
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null", "nat"}:
        return None
    try:
        number = float(text)
        if not math.isfinite(number):
            return None
        as_int = int(number)
        if number == as_int:
            return str(as_int)
    except (ValueError, OverflowError):
        pass
    return text


def normalize_cert_series(values: pd.Series) -> pd.Series:
    return values.map(normalize_cert)


def normalize_restype(value) -> Optional[str]:
    """Map official API spellings onto the dictionary enum (Failure / Assistance)."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value):
        return None
    text = str(value).strip()
    if text == "":
        return None
    key = text.upper()
    if key == "FAILURE":
        return PRIMARY_RESTYPE
    if key == "ASSISTANCE":
        return ASSISTANCE_RESTYPE
    return text


def clean_failures(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop and count failures without CERT; normalize types and dates."""
    if frame is None or frame.empty:
        empty = pd.DataFrame(
            columns=["CERT", "FAILDATE", "FAILYR", "RESTYPE", "RESTYPE1", "NAME", "CITYST"]
        )
        return empty, {"n_raw": 0, "n_dropped_missing_cert": 0, "n_kept": 0}

    raw = frame.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    n_raw = len(raw)
    raw["CERT"] = normalize_cert_series(raw["CERT"] if "CERT" in raw.columns else pd.Series([None] * n_raw))
    missing = raw["CERT"].isna()
    dropped = int(missing.sum())
    kept = raw.loc[~missing].copy()
    if "FAILDATE" in kept.columns:
        kept["FAILDATE"] = parse_date_series(kept["FAILDATE"])
    else:
        kept["FAILDATE"] = pd.NaT
    if "RESTYPE" in kept.columns:
        kept["RESTYPE"] = kept["RESTYPE"].map(normalize_restype)
    else:
        kept["RESTYPE"] = pd.Series([pd.NA] * len(kept), dtype="string")
    counts = {
        "n_raw": n_raw,
        "n_dropped_missing_cert": dropped,
        "n_kept": int(len(kept)),
        "n_primary_failure_events": int((kept["RESTYPE"] == PRIMARY_RESTYPE).sum()),
        "n_assistance_events": int((kept["RESTYPE"] == ASSISTANCE_RESTYPE).sum()),
    }
    return kept.reset_index(drop=True), counts


def primary_failure_events(failures: pd.DataFrame) -> pd.DataFrame:
    events = failures.loc[failures["RESTYPE"] == PRIMARY_RESTYPE, ["CERT", "FAILDATE"]].copy()
    events = events.dropna(subset=["CERT", "FAILDATE"])
    return events.sort_values(["CERT", "FAILDATE"]).drop_duplicates(["CERT", "FAILDATE"])


def assistance_events(failures: pd.DataFrame) -> pd.DataFrame:
    events = failures.loc[failures["RESTYPE"] == ASSISTANCE_RESTYPE, ["CERT", "FAILDATE"]].copy()
    events = events.dropna(subset=["CERT", "FAILDATE"])
    return events.sort_values(["CERT", "FAILDATE"]).drop_duplicates(["CERT", "FAILDATE"])


def first_event_on_or_after(events: pd.DataFrame, certs: pd.Series, origins: pd.Series) -> pd.Series:
    """Vectorized first event date for each (CERT, origin) with FAILDATE > origin."""
    if events.empty:
        return pd.Series(pd.NaT, index=certs.index)
    ev = events.sort_values(["CERT", "FAILDATE"])
    panel = pd.DataFrame({"CERT": certs.to_numpy(), "origin": parse_date_series(origins)})
    panel["_row"] = range(len(panel))
    merged = panel.merge(ev, on="CERT", how="left")
    merged = merged.loc[merged["FAILDATE"].isna() | (merged["FAILDATE"] > merged["origin"])]
    # Keep the earliest qualifying event per row.
    merged = merged.sort_values(["_row", "FAILDATE"])
    first = merged.drop_duplicates("_row", keep="first")
    out = pd.Series(pd.NaT, index=panel.index)
    out.iloc[first["_row"].to_numpy()] = first["FAILDATE"].to_numpy()
    return out


def attach_labels(
    panel: pd.DataFrame,
    failures: pd.DataFrame,
    origin_col: str = "origin",
    horizon_days: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """Add primary failure labels and a separate assistance flag for the origin window."""
    out = panel.copy()
    origin = parse_date_series(out[origin_col])
    window_end = origin + pd.Timedelta(days=int(horizon_days))
    out["origin"] = origin
    out["window_end"] = window_end

    fail_dates = first_event_on_or_after(primary_failure_events(failures), out["CERT"], origin)
    asst_dates = first_event_on_or_after(assistance_events(failures), out["CERT"], origin)
    out["next_failure_date"] = fail_dates.to_numpy()
    out["next_assistance_date"] = asst_dates.to_numpy()
    out["y_failure"] = (
        out["next_failure_date"].notna()
        & (out["next_failure_date"] > origin)
        & (out["next_failure_date"] <= window_end)
    ).astype(int)
    out["assistance_in_window"] = (
        out["next_assistance_date"].notna()
        & (out["next_assistance_date"] > origin)
        & (out["next_assistance_date"] <= window_end)
    ).astype(int)
    return out


def assert_no_banned_features(columns: list[str] | tuple[str, ...]) -> None:
    banned = [c for c in columns if c in BANNED_FEATURE_FIELDS]
    if banned:
        raise ValueError(
            "Banned failure-file fields cannot be used as features: " + ", ".join(banned)
        )
