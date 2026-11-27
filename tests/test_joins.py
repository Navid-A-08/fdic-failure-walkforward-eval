import pandas as pd

from src.features import clean_financials
from src.labels import clean_failures, normalize_cert


def test_cert_normalization_joins_string_and_numeric_forms():
    assert normalize_cert("24735") == "24735"
    assert normalize_cert(24735) == "24735"
    assert normalize_cert(24735.0) == "24735"
    assert normalize_cert("24735.0") == "24735"
    assert normalize_cert(" 24735 ") == "24735"
    assert normalize_cert(None) is None
    assert normalize_cert("") is None
    assert normalize_cert("nan") is None
    assert pd.isna(normalize_cert(float("nan"))) or normalize_cert(float("nan")) is None


def test_failures_without_cert_are_dropped_and_counted():
    raw = pd.DataFrame(
        {
            "CERT": ["24735", None, "", "nan"],
            "FAILDATE": ["2023-03-10", "1934-01-01", "1980-06-01", "1990-01-01"],
            "RESTYPE": ["Failure", "Failure", "Failure", "Assistance"],
            "NAME": ["SVB-like", "Early", "Missing", "Assist"],
        }
    )
    cleaned, counts = clean_failures(raw)
    assert counts["n_raw"] == 4
    assert counts["n_dropped_missing_cert"] == 3
    assert counts["n_kept"] == 1
    assert list(cleaned["CERT"]) == ["24735"]
    # The dropped rows must not be silently matched later.
    assert cleaned["CERT"].isna().sum() == 0


def test_duplicate_cert_repdte_identical_and_conflicting():
    raw = pd.DataFrame(
        {
            "CERT": [1, 1.0, "2", "2"],
            "REPDTE": ["1992-03-31", "19920331", "1992-03-31", "1992-03-31"],
            "ASSET": [100.0, 100.0, 200.0, 250.0],
            "EQ": [10.0, 10.0, 20.0, 20.0],
            "EQR": [10.0, 10.0, 10.0, 8.0],
        }
    )
    cleaned, counts = clean_financials(raw)
    # CERT 1 has two identical key rows (string vs float CERT, two date formats) — keep one.
    assert counts["n_dropped_identical_duplicates"] == 1
    # CERT 2 has conflicting EQR/ASSET — drop both conflicting rows and count them.
    assert counts["n_dropped_conflicting_duplicates"] == 2
    assert set(cleaned["CERT"]) == {"1"}
    assert len(cleaned) == 1


def test_financials_and_failures_join_after_normalization():
    failures_raw = pd.DataFrame(
        {
            "CERT": ["24735"],
            "FAILDATE": ["3/10/2023"],
            "RESTYPE": ["Failure"],
        }
    )
    financials_raw = pd.DataFrame(
        {
            "CERT": [24735.0],
            "REPDTE": ["20221231"],
            "ASSET": [1000.0],
            "EQR": [8.0],
        }
    )
    failures, _ = clean_failures(failures_raw)
    financials, _ = clean_financials(financials_raw)
    merged = financials.merge(failures, on="CERT", how="inner")
    assert len(merged) == 1
    assert merged.loc[0, "CERT"] == "24735"


def test_restype_case_is_normalized_to_official_enum():
    raw = pd.DataFrame(
        {
            "CERT": ["1", "2", "3"],
            "FAILDATE": ["2009-01-15", "2009-02-01", "2009-03-01"],
            "RESTYPE": ["FAILURE", "Assistance", "failure"],
        }
    )
    cleaned, counts = clean_failures(raw)
    assert counts["n_primary_failure_events"] == 2
    assert counts["n_assistance_events"] == 1
    assert set(cleaned["RESTYPE"]) == {"Failure", "Assistance"}
