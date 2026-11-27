# How to cite this work and its sources

## This repository

Please cite the repository, the frozen pre-registration, and the methods-and-results write-up together, for example:

Abdollahzadeh, Navid. *A Pre-Registered Walk-Forward Evaluation of Early-Warning Signals for U.S. FDIC-Insured Bank Failures*. Original evaluation code, 2026. MIT License. See `PRE_REGISTRATION.md` and `reports/methods_and_results.md`.

This local copy is a review-only implementation. It has not been published as a GitHub repository.

## Official data (not this project’s product)

Bank failure labels and quarterly financials are official public records retrieved from the FDIC BankFind Failures and Financials APIs:

- FDIC Bank Data API documentation: https://api.fdic.gov/banks/docs/
- Failures endpoint: https://api.fdic.gov/banks/failures
- Financials endpoint: https://api.fdic.gov/banks/financials
- Official Failed Bank List: https://www.fdic.gov/bank-failures/failed-bank-list

Where Call Report filing due dates or FFIEC Central Data Repository public-release rules are discussed, cite the FFIEC and the FDIC Call Report instruction materials listed in `PRE_REGISTRATION.md` and `reports/methods_and_results.md`.

Retrieval date, file hashes, and row counts are recorded in `data/hashes/DOWNLOAD_MANIFEST.md` after an official fetch.

U.S. government works are not subject to domestic copyright under 17 U.S.C. § 105. This project cites the FDIC and the FFIEC as sources, does not use agency seals, does not claim endorsement, and does not claim worldwide CC0 status for the data (copyright may be asserted in some jurisdictions outside the United States). Raw extracts are fetched by script and are not vendored as a unique dataset.

## Scientific ancestor (cited, not reproduced)

Cole, Rebel A., and Lawrence J. White. 2012. “Déjà Vu All Over Again: The Causes of U.S. Commercial Bank Failures This Time Around.” *Journal of Financial Services Research* 42 (1): 5–29. https://doi.org/10.1007/s10693-011-0116-9. SSRN: https://ssrn.com/abstract=1644983.

The citation above was checked against the published journal first page (volume, pages, DOI, and September 2011 online publication date) and the SSRN abstract page for paper 1644983. Cole and White (2012) is a scientific ancestor to cite. Their tables and findings are not this project’s results, and this repository is not a reproduction of that paper.

## Third-party software

Python packages used by this project keep their own licenses (including scikit-learn, LightGBM, pandas, matplotlib, and pytest) and are listed in `pyproject.toml`. They are dependencies, not re-licensed by the MIT license on this project’s original code.
