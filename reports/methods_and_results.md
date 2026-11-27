# Methods and results

Working title: *A Pre-Registered Walk-Forward Evaluation of Early-Warning Signals for U.S. FDIC-Insured Bank Failures*.

As-of date (UTC, from the official retrieval manifest): **2026-11-26**. Times below that do not already carry a zone are in Asia/Tehran unless labeled otherwise.

This write-up reports a single frozen confirmatory evaluation. The protocol was locked in `PRE_REGISTRATION.md` before confirmatory model fitting and before inspection of later-year case outcomes. A weak or negative result is a valid result.

## What was predeclared

- Official FDIC BankFind Failures and Financials APIs; no unofficial scrape, Kaggle dump, or paid vendor.
- Primary label: official `RESTYPE = Failure` with `FAILDATE` strictly after origin `T` and on or before `T + 365` calendar days. Assistance is tabulated separately and is not mixed into the primary label.
- Headline availability rule: `availability_date = REPDTE + 60` calendar days. The 45-day lag is a predeclared robustness check, not a number chosen after seeing results.
- Expanding-window walk-forward. Train only on earlier, already-matured examples. Confirmatory metrics only from origins whose 365-day windows have matured by the as-of date. Financials begin in 1992Q1; confirmatory origins begin in 2001. Pre-2001 origins are training history only.
- Models, in order: a CAMELS-style ratio rule (`risk_score = -z_EQR + z_NAASSETR + 0.5 * z_BROR`); L2 logistic regression; one LightGBM comparator (CPU).
- Primary metric: PR-AUC. Calibration for the two probability models. Decision metric under a labeled 20:1 cost scenario (`τ = 1/21` for probability models). 10:1 is a sensitivity only.
- `COST`, `QBFDEP`, and `QBFASSET` are never features.

Cole and White (2012) is a scientific ancestor to cite. Their tables and findings are not this project’s results.

## Data actually used

Official extracts were loaded from `data/raw`. The confirmatory as-of date is 2026-11-26 (UTC calendar date from the download manifest).

- Failures extract after CERT cleaning: 3629 of 4117 rows kept; 488 dropped for missing CERT; 3039 official Failure events; 590 Assistance events.
- Financials extract after cleaning: 1144778 of 1144778 rows kept; 0 identical CERT+REPDTE duplicates dropped; 0 conflicting duplicates dropped.

## Headline results (60-day availability lag)

Confirmatory bank-origins: **702,773** from **99** origins, of which **2,275** are primary failures in the 365-day window (overlapping windows mean one official failure can appear under more than one origin).

### Primary 20:1 cost scenario

| Model | N | Failures | Prevalence | PR-AUC | ROC-AUC (secondary) | Avg. decision cost | Flags (TP / FN / FP / TN) | ECE |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| ratio_rule | 702,773 | 2,275 | 0.003237 | 0.0301 | 0.9308 | 0.0331 | 1,670 / 605 / 11,173 / 689,325 | n/a |
| logit | 702,773 | 2,275 | 0.003237 | 0.1955 | 0.9108 | 0.0488 | 638 / 1,637 / 1,524 / 698,974 | 0.0011 |
| booster | 702,773 | 2,275 | 0.003237 | 0.2927 | 0.9588 | 0.0295 | 1,477 / 798 / 4,755 / 695,743 | 0.0015 |

### 10:1 sensitivity (not used to choose the headline)

| Model | N | Failures | Prevalence | PR-AUC | ROC-AUC (secondary) | Avg. decision cost | Flags (TP / FN / FP / TN) | ECE |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| ratio_rule | 702,773 | 2,275 | 0.003237 | 0.0301 | 0.9308 | 0.0299 | 746 / 1,529 / 5,751 / 694,747 | n/a |
| logit | 702,773 | 2,275 | 0.003237 | 0.1955 | 0.9108 | 0.0274 | 425 / 1,850 / 734 / 699,764 | 0.0011 |
| booster | 702,773 | 2,275 | 0.003237 | 0.2927 | 0.9588 | 0.0185 | 1,284 / 991 / 3,063 / 697,435 | 0.0015 |

### Era slices (descriptive only)

#### 2008-2012

| Model | N | Failures | Prevalence | PR-AUC | ROC-AUC (secondary) | Avg. decision cost | Flags (TP / FN / FP / TN) | ECE |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| ratio_rule | 158,976 | 1,882 | 0.011838 | 0.3154 | 0.9534 | 0.0999 | 1,511 / 371 / 8,458 / 148,636 | n/a |
| logit | 158,976 | 1,882 | 0.011838 | 0.2466 | 0.9050 | 0.1697 | 593 / 1,289 / 1,191 / 155,903 | 0.0078 |
| booster | 158,976 | 1,882 | 0.011838 | 0.3300 | 0.9475 | 0.0985 | 1,274 / 608 / 3,501 / 153,593 | 0.0059 |

#### 2013-2019

| Model | N | Failures | Prevalence | PR-AUC | ROC-AUC (secondary) | Avg. decision cost | Flags (TP / FN / FP / TN) | ECE |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| ratio_rule | 173,534 | 218 | 0.001256 | 0.1141 | 0.9560 | 0.0184 | 112 / 106 / 1,074 / 172,242 | n/a |
| logit | 173,534 | 218 | 0.001256 | 0.0874 | 0.9107 | 0.0220 | 39 / 179 / 240 / 173,076 | 0.0010 |
| booster | 173,534 | 218 | 0.001256 | 0.2179 | 0.9711 | 0.0107 | 166 / 52 / 815 / 172,501 | 0.0004 |

#### 2020-onward

| Model | N | Failures | Prevalence | PR-AUC | ROC-AUC (secondary) | Avg. decision cost | Flags (TP / FN / FP / TN) | ECE |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| ratio_rule | 111,169 | 50 | 0.000450 | 0.0008 | 0.7148 | 0.0090 | 4 / 46 / 76 / 111,043 | n/a |
| logit | 111,169 | 50 | 0.000450 | 0.0525 | 0.7227 | 0.0084 | 5 / 45 / 38 / 111,081 | 0.0013 |
| booster | 111,169 | 50 | 0.000450 | 0.0813 | 0.8125 | 0.0079 | 14 / 36 / 155 / 110,964 | 0.0001 |

#### pre-2008

| Model | N | Failures | Prevalence | PR-AUC | ROC-AUC (secondary) | Avg. decision cost | Flags (TP / FN / FP / TN) | ECE |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| ratio_rule | 259,094 | 125 | 0.000482 | 0.0197 | 0.8385 | 0.0124 | 43 / 82 / 1,565 / 257,404 | n/a |
| logit | 259,094 | 125 | 0.000482 | 0.0084 | 0.7263 | 0.0098 | 1 / 124 / 55 / 258,914 | 0.0007 |
| booster | 259,094 | 125 | 0.000482 | 0.0383 | 0.8458 | 0.0090 | 23 / 102 / 284 / 258,685 | 0.0003 |

Plain-language reading of the 60-day run:

Under the locked 60-day availability lag, confirmatory metrics were computed on 702,773 bank-origins (2,275 windowed primary failures). Failures in a 365-day window are rare in this pooled sample (prevalence 0.003237). A PR-AUC only slightly above prevalence is a weak ranking result; a clear gap above prevalence is a stronger one. The **ratio_rule** confirmatory PR-AUC was 0.0301 (secondary ROC-AUC 0.9308), with average 20:1 decision cost 0.0331 per scored bank-origin. The **logit** confirmatory PR-AUC was 0.1955 (secondary ROC-AUC 0.9108), with average 20:1 decision cost 0.0488 per scored bank-origin. The **booster** confirmatory PR-AUC was 0.2927 (secondary ROC-AUC 0.9588), with average 20:1 decision cost 0.0295 per scored bank-origin. These figures are not a trading result and not a claim about recoverable loss.

## Robustness check (45-day availability lag)

These numbers are reported because they were predeclared. They were not used to replace the 60-day headline lag.

Confirmatory bank-origins: **707,299** from **100** origins, of which **2,281** are primary failures in the window.

### Primary 20:1 cost scenario

| Model | N | Failures | Prevalence | PR-AUC | ROC-AUC (secondary) | Avg. decision cost | Flags (TP / FN / FP / TN) | ECE |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| ratio_rule | 707,299 | 2,281 | 0.003225 | 0.0279 | 0.9284 | 0.0324 | 1,692 / 589 / 11,144 / 693,874 | n/a |
| logit | 707,299 | 2,281 | 0.003225 | 0.2041 | 0.9141 | 0.0477 | 671 / 1,610 / 1,569 / 703,449 | 0.0011 |
| booster | 707,299 | 2,281 | 0.003225 | 0.3041 | 0.9625 | 0.0282 | 1,517 / 764 / 4,669 / 700,349 | 0.0014 |

Plain-language reading of the 45-day run:

Under the locked 45-day availability lag, confirmatory metrics were computed on 707,299 bank-origins (2,281 windowed primary failures). Failures in a 365-day window are rare in this pooled sample (prevalence 0.003225). A PR-AUC only slightly above prevalence is a weak ranking result; a clear gap above prevalence is a stronger one. The **ratio_rule** confirmatory PR-AUC was 0.0279 (secondary ROC-AUC 0.9284), with average 20:1 decision cost 0.0324 per scored bank-origin. The **logit** confirmatory PR-AUC was 0.2041 (secondary ROC-AUC 0.9141), with average 20:1 decision cost 0.0477 per scored bank-origin. The **booster** confirmatory PR-AUC was 0.3041 (secondary ROC-AUC 0.9625), with average 20:1 decision cost 0.0282 per scored bank-origin. These figures are not a trading result and not a claim about recoverable loss.

## Official 2023 cases under the locked models

The following table describes official Failures API events with `FAILDATE` in calendar year 2023, scored at the last eligible origin strictly before each `FAILDATE`, using the already-locked models. This is a case description, not a claim that a model “would have flagged” a named bank if the specification had been chosen after 2023.

| NAME                     |   CERT | RESTYPE   | FAILDATE   | last_origin   | report_date   |   days_from_origin_to_fail |   ratio_rule_score |   ratio_rule_flag_20 |   logit_proba |   logit_flag_20 |   booster_proba |   booster_flag_20 |
|:-------------------------|-------:|:----------|:-----------|:--------------|:--------------|---------------------------:|-------------------:|---------------------:|--------------:|----------------:|----------------:|------------------:|
| SILICON VALLEY BANK      |  24735 | Failure   | 2023-03-10 | 2023-03-01    | 2022-12-31    |                          9 |             0.3679 |                    0 |        0.0029 |               0 |          0.0001 |                 0 |
| SIGNATURE BANK           |  57053 | Failure   | 2023-03-12 | 2023-03-01    | 2022-12-31    |                         11 |           461.661  |                    0 |        0.0027 |               0 |          0.0001 |                 0 |
| FIRST REPUBLIC BANK      |  59017 | Failure   | 2023-05-01 | 2023-03-01    | 2022-12-31    |                         61 |           333.302  |                    0 |        0.003  |               0 |          0      |                 0 |
| HEARTLAND TRI-STATE BANK |  25851 | Failure   | 2023-07-28 | 2023-05-30    | 2023-03-31    |                         59 |             0.8069 |                    0 |        0.0011 |               0 |          0.0004 |                 0 |
| CITIZENS BANK            |   8758 | Failure   | 2023-11-03 | 2023-08-29    | 2023-06-30    |                         66 |             6.2175 |                    0 |        0.0031 |               0 |          0.1071 |                 1 |

SILICON VALLEY BANK (FAILDATE 2023-03-10, last origin 2023-03-01): ratio rule did not flag at 20:1; logit did not flag at 20:1; LightGBM did not flag at 20:1. SIGNATURE BANK (FAILDATE 2023-03-12, last origin 2023-03-01): ratio rule did not flag at 20:1; logit did not flag at 20:1; LightGBM did not flag at 20:1. FIRST REPUBLIC BANK (FAILDATE 2023-05-01, last origin 2023-03-01): ratio rule did not flag at 20:1; logit did not flag at 20:1; LightGBM did not flag at 20:1. HEARTLAND TRI-STATE BANK (FAILDATE 2023-07-28, last origin 2023-05-30): ratio rule did not flag at 20:1; logit did not flag at 20:1; LightGBM did not flag at 20:1. CITIZENS BANK (FAILDATE 2023-11-03, last origin 2023-08-29): ratio rule did not flag at 20:1; logit did not flag at 20:1; LightGBM flagged at 20:1. This is a description of scores under models locked before these case outcomes were inspected. It is not a claim that a model “would have flagged” any named 2023 failure if the specification had been chosen after the fact. Results across the 2023 official failures are mixed or model-dependent, and should be read that way.

45-day lag case table (robustness only):

| NAME                     |   CERT | RESTYPE   | FAILDATE   | last_origin   | report_date   |   days_from_origin_to_fail |   ratio_rule_score |   ratio_rule_flag_20 |   logit_proba |   logit_flag_20 |   booster_proba |   booster_flag_20 |
|:-------------------------|-------:|:----------|:-----------|:--------------|:--------------|---------------------------:|-------------------:|---------------------:|--------------:|----------------:|----------------:|------------------:|
| SILICON VALLEY BANK      |  24735 | Failure   | 2023-03-10 | 2023-02-14    | 2022-12-31    |                         24 |             0.3678 |                    0 |        0.0026 |               0 |          0.0001 |                 0 |
| SIGNATURE BANK           |  57053 | Failure   | 2023-03-12 | 2023-02-14    | 2022-12-31    |                         26 |           448.901  |                    0 |        0.0023 |               0 |          0.0002 |                 0 |
| FIRST REPUBLIC BANK      |  59017 | Failure   | 2023-05-01 | 2023-02-14    | 2022-12-31    |                         76 |           324.082  |                    0 |        0.0026 |               0 |          0.0001 |                 0 |
| HEARTLAND TRI-STATE BANK |  25851 | Failure   | 2023-07-28 | 2023-05-15    | 2023-03-31    |                         74 |             0.8068 |                    0 |        0.0011 |               0 |          0.0003 |                 0 |
| CITIZENS BANK            |   8758 | Failure   | 2023-11-03 | 2023-08-14    | 2023-06-30    |                         81 |             6.2162 |                    0 |        0.0032 |               0 |          0.0133 |                 0 |

## Limits

- BankFind / RISVIEW is a later research extract and may include revisions rather than as-filed values. The 60-day lag does not fix this.
- Item definitions drift. A field can be missing or differently defined in part of the sample; the locked missingness rule drops or substitutes inside a training window rather than inventing a long history.
- Failures without CERT are dropped and counted. The sample is a modern 2001-start walk-forward, not “since 1934.”
- Overlapping quarterly 365-day windows mean confirmatory observations are not independent. PR-AUC is still the predeclared pooled metric.
- The 20:1 cost numbers are a labeled student scenario. They are not recoverable cash, not FDIC P&L, and not a recommended supervisory rule.
- Access to `api.fdic.gov` was implemented from a computer outside Iran and is untested from the author’s network in Iran.
- This is not a trading strategy and not an official FDIC or FFIEC tool.

## Protocol amendments

- **Amendment 1 (27 November 2026, Asia/Tehran; recorded before any confirmatory fit or inspection of later-year results).** Clarify that pre-2001 origins exist only as matured training history for origins from 2001 onward, as stated in section 8a. Reason: the approved plan starts confirmatory origins in 2001 and starts financials in 1992Q1 “to give history before the first forecast origin,” and the locked training rule requires each training example’s 365-day window to have ended on or before the training cutoff. This amendment does not change the lag, horizon, field list, cost ratio, or model family.
- **Amendment 2 (27 November 2026, Asia/Tehran; recorded after a data-cleaning check and before any confirmatory re-fit or inspection of later-year case outcomes).** The official Failures API returned `RESTYPE` as `FAILURE` and `ASSISTANCE` (uppercase), not the dictionary enum spelling `Failure` / `Assistance` used in the plan and in section 3 of this file. The cleaning step now maps these values case-insensitively onto the official enum before labeling. Reason: without that normalization, the primary-label filter matched zero events, which is an implementation defect, not a scientific finding. This amendment does not change the lag, horizon, field list, cost ratio, or model family.

## Assistance

Implementation assistance from a coding agent was used to write evaluation code, tests, and this write-up under the frozen, human-approved protocol.
