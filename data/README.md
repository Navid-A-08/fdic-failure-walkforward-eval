# Data: official FDIC BankFind extracts

This folder holds official public records retrieved from the FDIC, plus hash manifests. The data are not this project’s unique product.

## Official sources

| Role | Source | URL |
|---|---|---|
| Event labels | FDIC BankFind Failures API (no API key) | https://api.fdic.gov/banks/failures |
| API documentation | FDIC Bank Data API docs | https://api.fdic.gov/banks/docs/ |
| Failure field dictionary | Official YAML | https://api.fdic.gov/banks/docs/failure_properties.yaml |
| Official failed-bank list | FDIC Failed Bank List | https://www.fdic.gov/bank-failures/failed-bank-list |
| Quarterly features | FDIC BankFind Financials API (no API key) | https://api.fdic.gov/banks/financials |
| Financial field dictionary | Official RISVIEW YAML | https://api.fdic.gov/banks/docs/risview_properties.yaml |

Amounts in the Financials API are in thousands of U.S. dollars.

## License and attribution

Cite the FDIC (and, where Call Report instructions or CDR public-release rules are used, the FFIEC). Do not use agency seals. Do not claim endorsement. Do not claim worldwide CC0. Raw extracts are fetched by script and must not be vendored in git as if they were a unique dataset.

`COST` (Estimated Loss), `QBFDEP`, and `QBFASSET` on the failure file are never used as model features.

## How to fetch

From the repository root, with the project’s virtual environment activated:

```bash
python -m src.fetch --dest data/raw --manifest data/hashes/DOWNLOAD_MANIFEST.md
```

The client paginates, pauses between requests (observed `x-ratelimit-limit: 20`), pins the download date, writes SHA-256 hashes under `data/hashes/`, and keeps raw extracts in `data/raw/` (gitignored).

Financials are requested from 1992Q1 onward, which is the first-slice feature window. If the official API is unreachable, stop. Do not switch to an unofficial scrape, a Kaggle dump, or a paid vendor.

## What is gitignored

- `data/raw/` — official extracts
- `data/processed/` — derived panels and score files

`data/hashes/` keeps the SHA-256 manifest and download date once data are fetched.
