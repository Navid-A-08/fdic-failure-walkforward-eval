import pandas as pd

from src.labels import attach_labels, clean_failures
from src.timing import is_available_at_origin, is_report_usable, training_outcome_matured
from src.walkforward import build_origin_panel, iter_walkforward_splits


def test_bank_quarter_not_available_before_availability_date():
    avail = pd.Timestamp("2021-03-01")
    assert is_available_at_origin(avail, "2021-03-01") is True
    assert is_available_at_origin(avail, "2021-02-28") is False


def test_row_with_repdte_on_or_after_faildate_is_excluded():
    assert is_report_usable("2023-03-31", "2023-03-10") is False
    assert is_report_usable("2023-03-10", "2023-03-10") is False
    assert is_report_usable("2022-12-31", "2023-03-10") is True
    assert is_report_usable("2022-12-31", None) is True


def test_training_example_whose_window_ends_after_origin_is_excluded():
    # T' = 2001-03-01; T' + 365 = 2002-03-01, so it is not matured at 2002-02-28.
    assert training_outcome_matured("2001-03-01", "2002-03-01") is True
    assert training_outcome_matured("2001-03-01", "2002-02-28") is False
    # Training origins must be strictly earlier than the cutoff.
    assert training_outcome_matured("2001-03-01", "2001-03-01") is False


def _synthetic_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tiny panel: two banks, a few quarters, one failure, one unusable late report."""
    financials = pd.DataFrame(
        {
            "CERT": ["1", "1", "1", "1", "2", "2", "2", "2"],
            "REPDTE": [
                "2000-12-31",
                "2001-03-31",
                "2001-06-30",
                "2001-09-30",
                "2000-12-31",
                "2001-03-31",
                "2001-06-30",
                "2001-09-30",
            ],
            "ASSET": [1000] * 8,
            "EQR": [8.0, 7.5, 7.0, 6.0, 10.0, 10.1, 10.2, 10.3],
            "NAASSETR": [1.0, 1.5, 2.0, 3.0, 0.2, 0.2, 0.2, 0.2],
            "BROR": [0.0] * 8,
            "ROAQ": [0.5] * 8,
            "DEPR": [80.0] * 8,
            "CHBALR": [5.0] * 8,
            "EEFFR": [60.0] * 8,
            "NTLNLSCOR": [0.1] * 8,
            "LNRECONSR": [5.0] * 8,
            "INTANR": [0.5] * 8,
        }
    )
    # Bank 1 fails on 2001-08-15, so the 2001-09-30 report is after FAILDATE
    # and must never be used. Bank 2 does not fail.
    failures = pd.DataFrame(
        {
            "CERT": ["1"],
            "FAILDATE": ["2001-08-15"],
            "RESTYPE": ["Failure"],
            "RESTYPE1": ["PA"],
            "NAME": ["Synthetic Failed Bank"],
            "CITYST": ["TEST, ST"],
        }
    )
    return financials, failures


def test_unusable_and_inactive_rows_are_dropped_from_origin_panel():
    financials, failures_raw = _synthetic_panel()
    failures, _ = clean_failures(failures_raw)
    panel = build_origin_panel(
        financials,
        failures,
        lag_days=60,
        as_of_date="2003-12-31",
    )
    # 2001-09-30 report for bank 1 has REPDTE after FAILDATE and must be absent.
    late = panel.loc[(panel["CERT"] == "1") & (panel["REPDTE"] == pd.Timestamp("2001-09-30"))]
    assert late.empty
    # Origin for 2001Q2 is 2001-08-29, after the 15 August failure; bank 1 is not still active.
    after_fail = panel.loc[(panel["CERT"] == "1") & (panel["origin"] >= pd.Timestamp("2001-08-15"))]
    assert after_fail.empty
    # At the last origin before failure (2001-03-31 + 60 = 2001-05-30), bank 1 is scored
    # and labeled a failure because 2001-08-15 is inside the 365-day window.
    target = panel.loc[
        (panel["CERT"] == "1") & (panel["origin"] == pd.Timestamp("2001-05-30"))
    ]
    assert len(target) == 1
    assert int(target["y_failure"].iloc[0]) == 1


def test_unmatured_origins_are_excluded_from_confirmatory_metrics():
    financials, failures_raw = _synthetic_panel()
    failures, _ = clean_failures(failures_raw)
    # As-of date 2002-05-01: origin 2001-05-30 + 365 = 2002-05-30 has not matured.
    panel = build_origin_panel(financials, failures, lag_days=60, as_of_date="2002-05-01")
    splits = list(iter_walkforward_splits(panel, as_of_date="2002-05-01"))
    confirmatory_origins = [t for t, _, _, flag in splits if flag]
    assert pd.Timestamp("2001-05-30") not in confirmatory_origins
    # Training at 2001-08-29 may use 2001-03-01 (2000Q4+60) only if that window has matured:
    # 2001-03-01 + 365 = 2002-03-01, which is after 2001-08-29, so it must not be in training.
    for origin, train, score, _ in splits:
        if origin == pd.Timestamp("2001-08-29"):
            assert not (train["origin"] + pd.Timedelta(days=365) > origin).any()
            assert (train["origin"] < origin).all() if len(train) else True


def test_assistance_is_not_mixed_into_primary_label():
    panel = pd.DataFrame(
        {
            "CERT": ["10", "11"],
            "origin": [pd.Timestamp("2001-03-01"), pd.Timestamp("2001-03-01")],
        }
    )
    failures = pd.DataFrame(
        {
            "CERT": ["10", "11"],
            "FAILDATE": [pd.Timestamp("2001-06-01"), pd.Timestamp("2001-06-01")],
            "RESTYPE": ["Failure", "Assistance"],
        }
    )
    labeled = attach_labels(panel, failures)
    assert int(labeled.loc[labeled["CERT"] == "10", "y_failure"].iloc[0]) == 1
    assert int(labeled.loc[labeled["CERT"] == "11", "y_failure"].iloc[0]) == 0
    assert int(labeled.loc[labeled["CERT"] == "11", "assistance_in_window"].iloc[0]) == 1
