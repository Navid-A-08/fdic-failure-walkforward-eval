from datetime import date

import pandas as pd

from src.protocol import HEADLINE_LAG_DAYS, ROBUSTNESS_LAG_DAYS
from src.timing import availability_date, era_label, origin_is_confirmatory, parse_date


def test_availability_date_is_repdte_plus_60_calendar_days():
    assert availability_date("2020-12-31", lag_days=60) == pd.Timestamp("2021-03-01")
    assert availability_date(date(2020, 12, 31), lag_days=HEADLINE_LAG_DAYS) == pd.Timestamp("2021-03-01")


def test_availability_date_45_day_robustness_path():
    assert availability_date("2020-12-31", lag_days=45) == pd.Timestamp("2021-02-14")
    assert availability_date("2020-12-31", lag_days=ROBUSTNESS_LAG_DAYS) == pd.Timestamp("2021-02-14")


def test_availability_date_handles_leap_day():
    assert availability_date("2020-02-29", lag_days=60) == pd.Timestamp("2020-04-29")
    assert availability_date("2020-02-29", lag_days=45) == pd.Timestamp("2020-04-14")


def test_parse_common_official_date_formats():
    expected = pd.Timestamp("2023-03-10")
    assert parse_date("2023-03-10") == expected
    assert parse_date("20230310") == expected
    assert parse_date("3/10/2023") == expected
    assert parse_date("2023-03-10T00:00:00") == expected


def test_era_labels_are_descriptive_slices_by_origin_date():
    assert era_label("2007-12-31") == "pre-2008"
    assert era_label("2008-01-01") == "2008-2012"
    assert era_label("2012-12-31") == "2008-2012"
    assert era_label("2013-01-01") == "2013-2019"
    assert era_label("2020-01-01") == "2020-onward"


def test_confirmatory_requires_matured_window_and_2001_start():
    as_of = "2026-11-26"
    assert origin_is_confirmatory("2025-08-29", as_of) is True
    # 2025-11-29 + 365 = 2026-11-29, after an as-of date of 26 November 2026.
    assert origin_is_confirmatory("2025-11-29", as_of) is False
    # Pre-2001 origins are training history only.
    assert origin_is_confirmatory("2000-12-15", as_of) is False
