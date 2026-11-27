"""Locked feature list, missingness rules, and feature-matrix construction."""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from src.labels import assert_no_banned_features, normalize_cert_series
from src.protocol import (
    BANNED_FEATURE_FIELDS,
    FEATURE_FALLBACKS,
    LOCKED_MODEL_FEATURES,
    MISSINGNESS_DROP_THRESHOLD,
    REQUIRED_ELIGIBILITY_FEATURES,
)
from src.timing import parse_date_series


class FeatureProtocolError(ValueError):
    """Raised when a banned field is requested as a model feature."""


def _as_list(columns: Iterable[str] | None) -> list[str]:
    if columns is None:
        return list(LOCKED_MODEL_FEATURES)
    return list(columns)


def reject_banned_features(feature_list: Sequence[str]) -> None:
    banned = [c for c in feature_list if c in BANNED_FEATURE_FIELDS]
    if banned:
        raise FeatureProtocolError(
            "Banned failure-file fields cannot appear in the model feature list: "
            + ", ".join(banned)
        )
    # Also reject sneaky aliases.
    upper = {c.upper() for c in feature_list}
    overlap = upper.intersection(BANNED_FEATURE_FIELDS)
    if overlap:
        raise FeatureProtocolError(
            "Banned failure-file fields cannot appear in the model feature list: "
            + ", ".join(sorted(overlap))
        )
    assert_no_banned_features(list(feature_list))


def add_constructed_fields(frame: pd.DataFrame) -> pd.DataFrame:
    """Add official-formula backups and log_asset. Does not use banned fields."""
    out = frame.copy()
    if "ASSET" in out.columns:
        asset = pd.to_numeric(out["ASSET"], errors="coerce")
        out["log_asset"] = np.where(asset > 0, np.log(asset), np.nan)
        if "NAASSETR" in out.columns and "NAASSET" in out.columns:
            official = pd.to_numeric(out["NAASSETR"], errors="coerce")
            constructed = np.where(asset > 0, 100.0 * pd.to_numeric(out["NAASSET"], errors="coerce") / asset, np.nan)
            out["NAASSETR"] = official.fillna(pd.Series(constructed, index=out.index))
        elif "NAASSET" in out.columns:
            out["NAASSETR"] = np.where(
                asset > 0,
                100.0 * pd.to_numeric(out["NAASSET"], errors="coerce") / asset,
                np.nan,
            )
    else:
        out["log_asset"] = np.nan
    return out


def clean_financials(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normalize CERT/REPDTE and detect conflicting CERT+REPDTE duplicates."""
    raw = frame.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    n_raw = len(raw)
    if "CERT" not in raw.columns or "REPDTE" not in raw.columns:
        raise ValueError("Financials must include CERT and REPDTE")
    raw["CERT"] = normalize_cert_series(raw["CERT"])
    raw["REPDTE"] = parse_date_series(raw["REPDTE"])
    raw = raw.loc[raw["CERT"].notna() & raw["REPDTE"].notna()].copy()

    # Convert numeric feature columns except identifiers.
    skip = {"CERT", "REPDTE", "RISDATE"}
    for col in raw.columns:
        if col in skip:
            continue
        if col in BANNED_FEATURE_FIELDS:
            # Should not be present; drop if a caller passed them through.
            raw = raw.drop(columns=[col])
            continue
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    raw = add_constructed_fields(raw)

    key = ["CERT", "REPDTE"]
    value_cols = [c for c in raw.columns if c not in key]
    n_key_dups = int(raw.duplicated(key, keep=False).sum())
    identical_drop = 0
    conflict_drop = 0
    if n_key_dups:
        groups = []
        for _, group in raw.groupby(key, sort=False):
            if len(group) == 1:
                groups.append(group)
                continue
            # Compare feature values; treat NaN as equal to NaN for this test.
            comparable = group[value_cols]
            all_same = True
            first = comparable.iloc[0]
            for i in range(1, len(comparable)):
                if not _rows_equivalent(first, comparable.iloc[i]):
                    all_same = False
                    break
            if all_same:
                identical_drop += len(group) - 1
                groups.append(group.iloc[[0]])
            else:
                conflict_drop += len(group)
        raw = pd.concat(groups, ignore_index=True) if groups else raw.iloc[0:0]
    counts = {
        "n_raw": n_raw,
        "n_kept": int(len(raw)),
        "n_duplicate_key_rows": n_key_dups,
        "n_dropped_identical_duplicates": identical_drop,
        "n_dropped_conflicting_duplicates": conflict_drop,
    }
    return raw.reset_index(drop=True), counts


def _rows_equivalent(a: pd.Series, b: pd.Series) -> bool:
    for col in a.index:
        va, vb = a[col], b[col]
        if pd.isna(va) and pd.isna(vb):
            continue
        if pd.isna(va) or pd.isna(vb):
            return False
        if isinstance(va, (float, np.floating)) or isinstance(vb, (float, np.floating)):
            if not math.isclose(float(va), float(vb), rel_tol=0, abs_tol=1e-12):
                return False
        elif va != vb:
            return False
    return True


def eligible_mask(frame: pd.DataFrame) -> pd.Series:
    asset_ok = pd.to_numeric(frame["ASSET"], errors="coerce") > 0 if "ASSET" in frame.columns else True
    eqr_ok = pd.to_numeric(frame["EQR"], errors="coerce").notna() if "EQR" in frame.columns else False
    return eqr_ok & asset_ok


def resolve_features_for_origin(
    train: pd.DataFrame,
    feature_list: Sequence[str] | None = None,
    missingness_threshold: float = MISSINGNESS_DROP_THRESHOLD,
) -> tuple[list[str], list[dict[str, str]]]:
    """Drop sparse features and apply predeclared fallbacks using training rows only."""
    features = _as_list(feature_list)
    reject_banned_features(features)
    notes: list[dict[str, str]] = []
    resolved: list[str] = []
    n = max(len(train), 1)
    for name in features:
        if name in REQUIRED_ELIGIBILITY_FEATURES:
            resolved.append(name)
            continue
        missing_rate = float(train[name].isna().mean()) if name in train.columns and len(train) else 1.0
        if missing_rate <= missingness_threshold:
            resolved.append(name)
            continue
        fallback = FEATURE_FALLBACKS.get(name)
        if fallback and fallback in train.columns:
            fb_rate = float(train[fallback].isna().mean()) if len(train) else 1.0
            if fb_rate <= missingness_threshold:
                resolved.append(fallback)
                notes.append(
                    {
                        "feature": name,
                        "action": "substitute",
                        "replacement": fallback,
                        "missing_rate": f"{missing_rate:.4f}",
                    }
                )
                continue
        notes.append({"feature": name, "action": "drop", "missing_rate": f"{missing_rate:.4f}"})
    reject_banned_features(resolved)
    return resolved, notes


def training_medians(train: pd.DataFrame, feature_list: Sequence[str]) -> dict[str, float]:
    reject_banned_features(feature_list)
    medians: dict[str, float] = {}
    for name in feature_list:
        series = pd.to_numeric(train[name], errors="coerce") if name in train.columns else pd.Series(dtype=float)
        med = series.median()
        medians[name] = float(med) if pd.notna(med) else 0.0
    return medians


def apply_training_medians(
    frame: pd.DataFrame,
    feature_list: Sequence[str],
    medians: dict[str, float],
) -> pd.DataFrame:
    reject_banned_features(feature_list)
    out = frame.copy()
    for name in feature_list:
        if name not in out.columns:
            out[name] = medians[name]
        else:
            out[name] = pd.to_numeric(out[name], errors="coerce").fillna(medians[name])
    return out


def build_feature_matrix(
    frame: pd.DataFrame,
    feature_list: Sequence[str] | None = None,
    medians: Optional[dict[str, float]] = None,
) -> pd.DataFrame:
    """Return the numeric feature matrix. Raises if banned fields are requested."""
    features = _as_list(feature_list)
    reject_banned_features(features)
    # Also refuse if the caller put banned names into an explicit list passing through frame attrs.
    present_banned = [c for c in frame.columns if c in BANNED_FEATURE_FIELDS]
    # Presence in the source frame is allowed only if they are not selected.
    if any(c in features for c in present_banned):
        raise FeatureProtocolError(
            "Banned failure-file fields cannot be used as features: " + ", ".join(present_banned)
        )
    work = frame
    if medians is not None:
        work = apply_training_medians(frame, features, medians)
    missing = [c for c in features if c not in work.columns]
    if missing:
        raise KeyError("Requested features are not in the frame: " + ", ".join(missing))
    matrix = pd.DataFrame({c: pd.to_numeric(work[c], errors="coerce") for c in features}, index=work.index)
    return matrix
