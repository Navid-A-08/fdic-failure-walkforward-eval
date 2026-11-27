# Pre-registration: A Pre-Registered Walk-Forward Evaluation of Early-Warning Signals for U.S. FDIC-Insured Bank Failures

**Status:** Frozen before confirmatory model fitting and before inspection of later-year (especially 2020–2026 and 2023 case-level) results.

**Date frozen:** 27 November 2026 (Asia/Tehran).

**Project path (local, review-only):** `/workspace/portfolio_idea/fdic-failure-walkforward-eval/`

This file locks the first-slice protocol. It follows `/workspace/portfolio_idea/FIRST_SLICE_PLAN.md`. If a later correction is unavoidable, it will be recorded as a dated amendment at the end of this file, with the reason, and will not be presented as if it had been the original pre-registration. Changing the lag, horizon, field list, cost ratio, or model family after seeing 2020–2026 or 2023 results would count as peeking.

A tiny official API smoke test (for example `limit=1`) is allowed only to check access. That is not permission to browse confirmatory-year results and then choose the specification.

---

## 1. Research question

Once a quarter’s official Call Report-based financials could conservatively have been known to the public, how well do (i) a predeclared CAMELS-style ratio rule and (ii) an L2-regularized logistic regression — compared with (iii) one gradient-boosted tree trained only on earlier, already-matured outcomes — rank FDIC-insured institutions that the official Failed Bank List later records as failures over a predeclared 365-day horizon, and how does a predeclared asymmetric decision-cost ratio change the operating threshold?

This is an evaluation design, not a new algorithm, not a trading strategy, and not an official supervisory tool. A weak or negative result is a valid result.

---

## 2. Sample years and as-of date

- Quarterly financials used as features: from **1992Q1** (`REPDTE` on or after 31 March 1992) onward.
- Walk-forward **forecast origins:** from the first origin with origin date `T` on or after **1 January 2001** through the last origin whose 365-day outcome window has fully matured by the predeclared as-of date.
- **As-of date:** the UTC calendar date of the official data retrieval, recorded in `data/hashes/DOWNLOAD_MANIFEST.md`, also stated in Asia/Tehran. The last confirmatory origin is the latest origin `T` for which `T + 365 calendar days` is on or before that as-of date.
- The sample is a modern CERT-era walk-forward starting in 2001. This project does not advertise “all failures since 1934.”
- Recent quarters whose outcomes have not yet matured are excluded from confirmatory metrics.

---

## 3. Event definition and joins

- **Primary label:** an official Failures API event with `RESTYPE = Failure` and a `FAILDATE` strictly after origin `T` and on or before `T + 365` calendar days.
- **Assistance:** official `RESTYPE = Assistance` events are documented and tabulated separately. They are not silently mixed into the primary failure label. 2023 (and other) resolutions are not relabeled from news stories.
- **Join key:** `CERT`, after consistent type normalization (the Failures dictionary types `CERT` as a string; the Financials dictionary types it as a number). Normalization: trim whitespace; treat empty / `None` / `NaN` as missing; if the value is numeric-like, convert through integer (so `24735.0` and `"24735"` match) and store as a decimal-digit string with no leading zeros.
- Failures **without `CERT` are dropped and counted**, not invented or silently matched.
- Duplicate `CERT + REPDTE` rows: if values used as features are identical, keep one row; if they conflict, drop all conflicting duplicates for that key and record the count.
- A bank that has already failed (`FAILDATE` on or before `T`) is not “still active” and is not scored at `T`.

---

## 4. Field list

### 4.1 Fetched from the Failures API (event file)

`CERT`, `FAILDATE`, `FAILYR`, `RESTYPE`, `RESTYPE1`, `NAME`, `CITYST`, `CITY`, `PSTALP`.

`COST`, `QBFDEP`, and `QBFASSET` may be retrieved with the official event record **only** for optional ex-post descriptive case tables, clearly labeled as not used in ranking or threshold choice. They are **never features**, never predictors, and never inputs to threshold choice.

### 4.2 Fetched from the Financials API (BankFind / RISVIEW)

Identifiers: `CERT`, `REPDTE`, `RISDATE`.

Dollar amounts (thousands of U.S. dollars; used for checks and for constructing a ratio only when the official ratio is missing for a row): `ASSET`, `EQ`, `NETINC`, `DEP`, `BRO`, `CHBAL`, `NALNLS`, `NAASSET`, `NTLNLS`, `NTLNLSQ`, `LNRECONS`, `INTAN`.

Official ratios and related fields: `EQR`, `ROA`, `ROAQ`, `DEPR`, `BROR`, `CHBALR`, `EEFFR`, `NAASSETR`, `NTLNLSCOR`, `NTLNLSCOQR`, `LNRECONSR`, `INTANR`.

### 4.3 Locked model features

The logit and tree models use this locked list only:

| Feature | Official source | Role |
|---|---|---|
| `EQR` | Official equity capital ratio (`EQ / ASSET`, percent) | Capital |
| `ROAQ` | Official quarterly return on assets | Earnings |
| `DEPR` | Official total deposits / assets, percent | Funding |
| `BROR` | Official brokered deposits / assets, percent | Funding / liquidity |
| `CHBALR` | Official cash and due from / assets, percent | Liquidity |
| `EEFFR` | Official efficiency ratio | Efficiency |
| `NAASSETR` | Official nonaccrual-total-assets / assets, percent | Asset quality |
| `NTLNLSCOR` | Official total loans and leases net charge-offs ratio | Asset quality |
| `LNRECONSR` | Official construction and land-development loans / assets, percent | Concentration |
| `INTANR` | Official intangible assets / assets, percent | Intangibles |
| `log_asset` | Constructed: natural log of `ASSET` when `ASSET > 0`; otherwise missing | Size control |

**Clarification, locked here before any confirmatory fit:** the first-slice plan listed `NAASSET` as “nonaccrual” / “nonaccrual-to-assets.” In the official RISVIEW dictionary, `NAASSET` is the dollar stock “NONACCRUAL-TOTAL ASSETS,” and `NAASSETR` is the official percentage ratio (`NAASSET / ASSET`). The locked feature is the official ratio `NAASSETR`. If `NAASSETR` is missing for a row but `NAASSET` and `ASSET > 0` are present, the same official formula `100 * NAASSET / ASSET` may be used for that row and recorded. Likewise, `NTLNLS` is a dollar flow; the locked feature is the official ratio `NTLNLSCOR`.

`ROA` is fetched as a fallback if `ROAQ` must be dropped at an origin under the missingness rule below. `NTLNLSCOQR` is fetched as a fallback if `NTLNLSCOR` must be dropped under that rule. Fallbacks are applied only under the predeclared missingness rule, not after seeing confirmatory metrics.

**Banned as features, always:** `COST`, `QBFDEP`, `QBFASSET`. The feature-matrix builder must reject them.

Stretch fields `DEPUNINS` and `CB` are **not** in this first-slice feature list.

### 4.4 Missingness (predeclared)

- A bank-origin is eligible only if `EQR` is non-missing and `ASSET > 0`.
- At each origin, using **training rows only**, if a locked feature other than `EQR` is missing for more than 25% of eligible training rows, drop that feature at that origin (train and score). If the dropped feature is `ROAQ`, substitute `ROA` only if `ROA` itself is missing for at most 25% of those training rows; if the dropped feature is `NTLNLSCOR`, substitute `NTLNLSCOQR` under the same 25% test. Otherwise leave it dropped. Record every drop or substitution.
- Otherwise, median-impute that feature using the training-window median at that origin (the same median is applied to the score set). Do not impute from later periods. Do not silently invent a long missing history.
- The ratio rule has its own missingness rule in section 7.1.

---

## 5. Timing rule

Headline availability rule:

> **`availability_date = REPDTE + 60 calendar days`.**

A bank-quarter may be used as a feature at forecast origin `T` only if `availability_date <= T`.

**Predeclared robustness check (reported, not selected after seeing results):** recompute the main metrics under `REPDTE + 45 calendar days`. Do not switch the headline lag to 45 days because it looks better on 2023 or any other confirmatory slice.

Forecast origins are quarterly, on each quarter’s availability date under the lag being used (60 days for the headline run; 45 days for the robustness run). At origin `T`, the current available quarter `Q*(T)` is the latest `REPDTE` in the extract whose availability date is on or before `T`. A bank is scored at `T` only if it has a financial report at exactly `Q*(T)` (and satisfies the hard constraints below). Stale last-filings from earlier quarters are not carried forward.

Horizon: failure with `FAILDATE` strictly after `T` and on or before `T + 365` calendar days (`pandas.Timedelta(days=365)`, not a calendar-year offset).

### Hard constraints (apply under every lag)

1. Never use a financial row with `REPDTE` on or after that institution’s `FAILDATE`.
2. Never use a financial row whose `availability_date` is after the forecast origin `T`.
3. Never train on an example whose 365-day outcome window has not fully matured by the training cutoff (for an expanding-window fit at origin `T`, every training outcome window must end on or before `T`: training origins `T'` satisfy `T' < T` and `T' + 365 days <= T`).
4. A forecast origin enters the confirmatory metrics only when its own 365-day window has fully matured by the predeclared as-of date.
5. Failure-file fields `COST`, `QBFDEP`, and `QBFASSET` are never features.

---

## 6. Metrics and cost ratios

- **Primary discrimination metric:** PR-AUC (average precision) on scored bank-origin units, pooled across confirmatory origins. ROC-AUC may be reported as a secondary number only.
- **Calibration:** for the two probability models (logit and tree), a reliability diagram (or binned calibration table), expected calibration error (ECE, 10 equal-width probability bins, weighted by bin count), and a short numeric summary. The ratio rule is reported as a score; this first slice does **not** invent a probability for the ratio rule.
- **Predeclared cost-sensitive decision metric:** average decision cost per scored bank-origin under the locked **20:1** cost ratio (cost of a missed failure versus cost of a false alarm). This is a labeled student scenario, not FDIC or investor P&L, not recoverable cash, and not a claim that a supervisor should use the threshold.
  - Correct classification costs 0; a missed failure (`y = 1`, flag = 0) costs 20; a false alarm (`y = 0`, flag = 1) costs 1.
  - For probability models, the predeclared Bayes threshold is `τ = 1 / (1 + 20) = 1/21`, applied to predicted probabilities. Flag if `p >= τ`.
  - For the ratio rule, apply the training-only cutoff rule in section 7.1.
- **10:1** is a predeclared sensitivity only (`τ = 1/11` for probability models; the ratio-rule cutoff is re-chosen on training data under 10:1). It is not a tuning knob.

Era slices — pre-2008 (`T < 2008-01-01`), 2008–2012 (`2008-01-01 <= T <= 2012-12-31`), 2013–2019 (`2013-01-01 <= T <= 2019-12-31`), and 2020 through the last matured origin (`T >= 2020-01-01`) — are descriptive summaries of the same frozen protocol. They are not used to pick fields, lags, or models. Eras are sliced by forecast origin date `T`.

**2023 cases.** After the protocol is frozen and the confirmatory run is complete, describe how official failures (and, separately, official assistance) with `FAILDATE` in calendar year 2023 were scored by the already-locked models at the last eligible origin strictly before each `FAILDATE`. Do not claim that “the model would have flagged SVB” if that would overstate a post-hoc specification. If discrimination in 2023 is weak or mixed, say so.

---

## 7. Models

Baselines first. One tree model second. No architecture search as the headline. All three models are refit at each walk-forward origin on eligible history only. CPU only. No GPU fine-tune and no language model.

Random seed for any stochastic fitting component: `20261127`.

### 7.1 Tiny CAMELS-style ratio rule (baseline)

Inputs: `EQR`, `NAASSETR`, and `BROR` (the optional brokered-deposit term is included).

At each origin, using the training sample only, compute the training median and training IQR for each of the three inputs. If IQR is 0, use the training standard deviation; if that is also 0, use 1. Standardize:

`z = (value - training median) / training scale`.

If `BROR` is missing for a scored or training row, that row’s `z_BROR` is 0 (neutral). If `EQR` or `NAASSETR` is missing after the eligibility rule, the row is not scored by the ratio rule.

Predeclared risk score (higher = higher risk):

> **`risk_score = -z_EQR + z_NAASSETR + 0.5 * z_BROR`**

Weights are locked: capital and asset quality have weight 1; brokered deposits have weight 0.5. These weights are not retuned on confirmatory years.

PR-AUC for this model uses the continuous `risk_score`. For the cost-sensitive decision, on the training sample only, choose the threshold that minimizes average decision cost under the relevant cost ratio (20:1 primary; 10:1 sensitivity), evaluating candidate thresholds at training-score quantiles from the 50th to the 99th percentile in 1-percentage-point steps, plus the minimum and maximum training scores. Apply that locked training-only threshold to the current origin’s scores. No confirmatory-year information is used to choose the form or the cutoff.

### 7.2 L2-regularized logistic regression (baseline)

scikit-learn `LogisticRegression` with `penalty="l2"`, `solver="lbfgs"`, `max_iter=2000`, no class-weight rebalancing (the cost ratio is applied at the threshold, not in the loss). Features are standardized with training mean and standard deviation (standard deviation of 0 replaced by 1).

Regularization grid, locked: `C ∈ {0.01, 0.1, 1.0, 10.0}`. Selection is only inside the training window available at that origin: a time-respecting 3-fold split of training origins (contiguous time blocks, earliest to latest). Choose the `C` that maximizes mean validation PR-AUC. If a fold or the whole grid cannot be scored (for example, no positive in a fold), fall back to `C = 1.0`. No fields are added after seeing later-year results.

Predicted probability threshold: `1/21` (20:1) or `1/11` (10:1 sensitivity).

### 7.3 One gradient-boosted tree (comparator)

One **LightGBM** model, CPU only (`n_jobs=1`). This choice is made here, before the confirmatory run. If LightGBM cannot be installed in the review environment, **XGBoost** will be substituted and that substitution will be recorded as a dated amendment in this file **before** the confirmatory evaluation is run. The library will not be switched after seeing confirmatory results.

Locked settings: `objective="binary"`, `learning_rate=0.05`, `n_estimators=200`, `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=20261127`. Small grid only, selected inside the training window: `num_leaves ∈ {15, 31}` and `min_child_samples ∈ {50, 200}`. Selection: hold out the last 20% of training origins (by time) as a validation tail; choose the pair that maximizes validation PR-AUC. If the tail has fewer than 5 positives, use the default `num_leaves=15`, `min_child_samples=100` without grid selection. LightGBM may use native missing-value handling for residual missings after the section 4.4 rule; no extra imputation beyond that rule is required for the tree.

---

## 8. Walk-forward design

Expanding window. At each quarterly origin `T` (the availability date of the latest eligible quarter under the lag in force):

1. Train only on earlier, already-matured examples (`T' < T` and `T' + 365 days <= T`).
2. Score banks that are still active at `T` and that have an eligible financial report for `Q*(T)`.
3. Pool confirmatory scores only from origins whose 365-day windows have matured by the as-of date.

The same bank failure may appear under more than one origin because quarterly windows overlap; that is a property of the design and will be disclosed, not “fixed” after seeing results.

Pre-2001 origins are used only as training history (section 8a).

---

## 9. What would count as peeking

Any of the following, after seeing 2020–2026 results or 2023 case-level outcomes, would be peeking:

- Changing the headline availability lag, or switching the headline from 60 days to 45 days because 45 looks better.
- Changing the 365-day horizon, the 20:1 primary cost ratio, or the Bayes threshold formula.
- Adding, dropping, or reweighting model features (except under the already-locked missingness rule applied inside a training window).
- Changing the ratio-rule formula or its predeclared weights.
- Replacing the model family, or running an architecture / library bake-off, after seeing confirmatory results.
- Tuning hyperparameters on confirmatory years, or using era slices as tuning knobs.
- Relabeling official 2023 resolutions from news, or training on `COST` / `QBFDEP` / `QBFASSET`.
- Including origins whose outcome windows have not matured in the confirmatory metrics.

---

## 8a. Training history before the first confirmatory origin

Forecast origins used in confirmatory metrics start in 2001. To give those origins already-matured training examples, the same origin-construction and labeling rules are also applied to earlier quarters, beginning with the availability date of 1992Q1. Those pre-2001 origins are used **only** as training history. They are never pooled into confirmatory metrics, era slices, or the 2023 case table.

This is how the plan’s 1992Q1 feature history is used. Without it, a 2001 origin would have no earlier origin whose 365-day window had already matured.

---

## 10. Amendments

**Amendment 1 (27 November 2026, Asia/Tehran; recorded before any confirmatory fit or inspection of later-year results).** Clarify that pre-2001 origins exist only as matured training history for origins from 2001 onward, as stated in section 8a. Reason: the approved plan starts confirmatory origins in 2001 and starts financials in 1992Q1 “to give history before the first forecast origin,” and the locked training rule requires each training example’s 365-day window to have ended on or before the training cutoff. This amendment does not change the lag, horizon, field list, cost ratio, or model family.

**Amendment 2 (27 November 2026, Asia/Tehran; recorded after a data-cleaning check and before any confirmatory re-fit or inspection of later-year case outcomes).** The official Failures API returned `RESTYPE` as `FAILURE` and `ASSISTANCE` (uppercase), not the dictionary enum spelling `Failure` / `Assistance` used in the plan and in section 3 of this file. The cleaning step now maps these values case-insensitively onto the official enum before labeling. Reason: without that normalization, the primary-label filter matched zero events, which is an implementation defect, not a scientific finding. This amendment does not change the lag, horizon, field list, cost ratio, or model family.
