# A Pre-Registered Walk-Forward Evaluation of Early-Warning Signals for U.S. FDIC-Insured Bank Failures

This repository is a pre-registered, walk-forward evaluation of simple early-warning models for U.S. FDIC-insured bank failures, using official FDIC BankFind data and a conservative Call Report availability lag. It is a student research artifact. It is not an official FDIC or FFIEC tool, not a trading strategy, and not a claim that a model “would have flagged” any specific 2023 failure if the specification was chosen after the fact.

The contribution is the evaluation design: a written protocol, a filing-lag rule, baselines before a tree model, a cost-sensitive threshold that is declared rather than tuned on the test years, and an honest write-up. Bank-failure prediction is not a new topic. A weak or negative result is still a valid result under this design.

Data are official public records retrieved from the FDIC. They are not this project’s unique product. This work is not affiliated with or endorsed by the FDIC or the FFIEC. Raw extracts are fetched by script and are not vendored as a unique dataset. `COST` (estimated resolution loss) is never used as a predictor.

BankFind financials may include later revisions rather than as-filed values. Access to `api.fdic.gov` was verified on a computer outside Iran and is untested from the author’s network in Iran.

## Question

Once a quarter’s official Call Report-based financials could conservatively have been known to the public, how well do a predeclared CAMELS-style ratio rule and an L2-regularized logistic regression — compared with one gradient-boosted tree trained only on earlier, already-matured outcomes — rank FDIC-insured institutions that the official Failed Bank List later records as failures over a 365-day horizon, and how does a predeclared 20:1 decision-cost ratio change the operating threshold?

## Protocol (summary)

The locked protocol is in [`PRE_REGISTRATION.md`](PRE_REGISTRATION.md). Headline rules:

- Availability date = `REPDTE + 60` calendar days. A 45-day lag is a predeclared robustness check, not a number to pick after seeing results.
- Horizon: official `RESTYPE = Failure` with `FAILDATE` strictly after origin `T` and on or before `T + 365` days.
- Walk-forward expanding window, confirmatory metrics only from origins whose 365-day windows have matured. Sample starts with 1992Q1 financials and 2001 forecast origins, not “since 1934.”
- Models, in order: a tiny CAMELS-style ratio rule (`EQR`, `NAASSETR`, `BROR`); L2 logistic regression; one LightGBM comparator (CPU).
- Primary metric: PR-AUC. Also calibration for the probability models, and average decision cost under a 20:1 scenario (`τ = 1/21`). A 10:1 ratio is a sensitivity only.

Cole and White (2012) is a scientific ancestor to cite (see [`CITATION.md`](CITATION.md)). Their results are not this project’s results.

## Results

Frozen confirmatory run, 60-day availability lag: 702,773 bank-origins across 99 forecast origins, with 2,275 failures in the 365-day window (prevalence 0.32%).

| Model | PR-AUC (primary) | ROC-AUC (secondary) |
| --- | --- | --- |
| Ratio rule (baseline) | 0.030 | 0.931 |
| L2 logistic | 0.196 | 0.911 |
| LightGBM | 0.293 | 0.959 |

<p align="center">
  <img src="reports/figures/pr_curve_lag60.png" width="520" alt="Precision-recall curves for the ratio rule, logistic and LightGBM models at the 60-day lag">
</p>

Both learned models rank failures far above the 0.32% base rate, and LightGBM ranks best. The predeclared 45-day robustness check gives the same ordering. Results for the 2023 failures are mixed: at the 20:1 cost threshold, no model flagged Silicon Valley Bank, Signature or First Republic before they failed. Full tables, calibration and the 2023 case descriptions are in [`reports/methods_and_results.md`](reports/methods_and_results.md).

## How to run

Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m pytest

python -m src.fetch --dest data/raw --manifest data/hashes/DOWNLOAD_MANIFEST.md
python -m src.evaluate --data data/raw --out reports
```

Fetch only from the official no-key FDIC APIs. If that access fails, stop. Do not switch to an unofficial scrape, a Kaggle dump, or a paid vendor.

## License

Original evaluation code, tests, and write-up are under the MIT License, Copyright (c) 2026 Navid Abdollahzadeh. See [`LICENSE`](LICENSE). Official data remain FDIC/FFIEC public records; see [`data/README.md`](data/README.md) and [`CITATION.md`](CITATION.md).

## Assistance

Implementation assistance from a coding agent was used to write evaluation code, tests, and documentation under a frozen, human-approved protocol. The pre-registration, timing rules, and confirmatory interpretation are intended to be read as a student research artifact, not as official or automated advice.
