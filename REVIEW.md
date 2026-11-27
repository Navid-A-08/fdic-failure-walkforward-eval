# Independent review note

**To:** Navid (for review); Chief (to relay)  
**From:** Independent reviewer (local review only)  
**Date:** 27 November 2026, 16:02 Asia/Tehran  
**Project:** `/workspace/portfolio_idea/fdic-failure-walkforward-eval/`  
**Status:** Local, frozen confirmatory evaluation. **Nothing has been published or pushed.** There is no git repository and no GitHub remote.

This note is an independent check of a finished run. The protocol was not retuned after seeing results. No evaluate run was started, and FDIC data were not re-fetched. Local extracts were read only to cross-check written counts and hashes.

---

## 1. What was run

A single frozen confirmatory evaluation under `PRE_REGISTRATION.md` (frozen 27 November 2026, Asia/Tehran; source and protocol files are dated about 02:47 that morning, before confirmatory fitting).

- Official extracts were already on disk from a BankFind retrieval at **2026-11-26T22:01:29+00:00** (27 November 2026, 01:31:29 Asia/Tehran). Confirmatory as-of date: **2026-11-26** (UTC calendar date).
- `src.evaluate` completed at **15:51 Asia/Tehran on 27 November 2026** with exit code 0 (`logs/evaluate_exit_code.txt`; `reports/methods_and_results.md` and lag-45 outputs share that 15:51 timestamp). Lag-60 reports were written earlier the same day at 10:01 Asia/Tehran.
- Headline lag: **60 calendar days**. Predeclared robustness lag: **45 calendar days**. Both lags completed.
- Walk-forward scored 104 origins from 2001 onward under each lag. Confirmatory metrics used only origins whose 365-day window had matured by the as-of date: **99** origins under the 60-day lag (through 2025-08-29) and **100** under the 45-day lag (through 2025-11-14). Four 2026 origins, and the 60-day origin 2025-11-29, were scored but **excluded** from confirmatory metrics as not-yet-matured.
- Pre-2001 origins exist only as matured training history (Amendment 1). They are not in confirmatory metrics, era slices, or the 2023 case table.

Two protocol amendments are recorded in `PRE_REGISTRATION.md` and repeated in the write-up. Neither changes lag, horizon, field list, cost ratio, or model family:

1. Pre-2001 origins are training history only (recorded as before confirmatory fit).
2. Official `RESTYPE` values `FAILURE` / `ASSISTANCE` are mapped case-insensitively onto the dictionary enum (recorded after a cleaning check, before confirmatory re-fit / later-year case inspection). Without that mapping the primary-label filter would have matched zero events.

---

## 2. Match to the pre-registration

The implemented protocol matches the locked file on the points that matter:

- 60-day headline lag; 45-day reported only as a predeclared robustness check, not as a selected alternative.
- Horizon 365 calendar days; primary label official `RESTYPE = Failure`; assistance held separate.
- Expanding-window training only on earlier, already-matured examples (`T' < T` and `T' + 365 <= T`).
- Confirmatory metrics exclude not-yet-matured origins and pre-2001 training history.
- Models in order: CAMELS-style ratio rule (`risk_score = -z_EQR + z_NAASSETR + 0.5 * z_BROR`); L2 logistic regression; one LightGBM comparator (CPU).
- Primary metric PR-AUC; ROC-AUC secondary; ECE (10 equal-width bins) for the two probability models; 20:1 primary decision cost with `τ = 1/21` for probability models; 10:1 sensitivity only.
- Locked feature list only. `COST`, `QBFDEP`, and `QBFASSET` are banned as features in `src/protocol.py` and rejected by `src/features.py`. Tests cover that ban. The failure-file extract still contains those columns, as allowed for optional description; they are not in the feature matrix or used to choose thresholds.
- Sample: financials from 1992Q1; confirmatory origins from 2001, not “since 1934.”

`reports/methods_and_results.md` was written by the evaluator from the JSON summaries. It does not treat the 45-day lag as a better specification, does not claim official-supervisory usefulness, cites Cole and White (2012) only as a scientific ancestor without reproducing their tables, and records BankFind revision risk, CERT-missing drops, the 2001 start, overlapping windows, the student 20:1 scenario, untested access from Iran, and that this is not a trading strategy or an FDIC/FFIEC tool.

---

## 3. Headline 60-day results

Independent recomputation from `data/processed/scores_lag60.parquet` (sklearn average precision / ROC-AUC, and `(20 × FN + FP) / N`) matches `reports/results_lag60.json` and the rounded figures in `methods_and_results.md`. No numeric mismatch was found.

Confirmatory sample: **702,773** bank-origins from **99** origins, of which **2,275** are primary failures in the 365-day window (prevalence **0.003237**). Overlapping windows mean one official failure can appear under more than one origin.

Primary 20:1 cost scenario:

| Model | N | Failures | Prevalence | PR-AUC | ROC-AUC (secondary) | Avg. 20:1 decision cost | Flags (TP / FN / FP / TN) | ECE |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| ratio_rule | 702,773 | 2,275 | 0.003237 | 0.0301 | 0.9308 | 0.0331 | 1,670 / 605 / 11,173 / 689,325 | n/a |
| logit | 702,773 | 2,275 | 0.003237 | 0.1955 | 0.9108 | 0.0488 | 638 / 1,637 / 1,524 / 698,974 | 0.0011 |
| booster | 702,773 | 2,275 | 0.003237 | 0.2927 | 0.9588 | 0.0295 | 1,477 / 798 / 4,755 / 695,743 | 0.0015 |

Reading, without overclaim:

- Failures are rare. A PR-AUC only slightly above prevalence is a weak ranking result. The ratio rule (0.0301 vs 0.003237) is a modest lift on the primary metric. Logit (0.1955) and LightGBM (0.2927) show a clearer gap above prevalence on PR-AUC.
- High secondary ROC-AUC (0.91–0.96) should not be over-read in a rare-event setting; PR-AUC is the locked primary metric, and the write-up treats ROC that way.
- Under the locked 20:1 threshold, LightGBM has the lowest average decision cost (0.0295). The ratio rule (0.0331) is next. Logit has a better PR-AUC than the ratio rule but a **worse** 20:1 cost (0.0488), because the Bayes threshold is conservative here (638 TP / 1,637 FN, versus 1,670 / 605 for the ratio rule). These costs are a labeled student scenario, not recoverable cash or FDIC P&L.
- Era slices (descriptive only, same frozen protocol) show that overall numbers are dominated by 2008–2012 (1,882 of 2,275 windowed positives; booster PR-AUC 0.3300). In the 2020-onward slice, discrimination is much weaker: ratio-rule PR-AUC **0.0008** (prevalence 0.000450), logit **0.0525**, booster **0.0813**, on 50 windowed positives among 111,169 bank-origins. The write-up reports these tables but does not highlight that contrast in the overall plain-language paragraph. That is a context point for readers, not a hidden number.

The 60-day PR and calibration figures are consistent with these values (PR AP labels 0.03 / 0.20 / 0.29, prevalence line 0.0032). Low ECE is compatible with jumpy high-probability bins: almost all mass sits at very small predicted probabilities.

---

## 4. 45-day robustness (a check, not a better spec)

These numbers were predeclared and were not used to replace the 60-day headline lag. The confirmatory samples are not identical (one extra matured origin under the 45-day calendar).

Confirmatory sample: **707,299** bank-origins from **100** origins, of which **2,281** are primary failures (prevalence **0.003225**).

Primary 20:1:

| Model | PR-AUC | ROC-AUC (secondary) | Avg. 20:1 decision cost | Flags (TP / FN / FP / TN) | ECE |
|---|---:|---:|---:|---|---:|
| ratio_rule | 0.0279 | 0.9284 | 0.0324 | 1,692 / 589 / 11,144 / 693,874 | n/a |
| logit | 0.2041 | 0.9141 | 0.0477 | 671 / 1,610 / 1,569 / 703,449 | 0.0011 |
| booster | 0.3041 | 0.9625 | 0.0282 | 1,517 / 764 / 4,669 / 700,349 | 0.0014 |

Direction: the qualitative ranking is unchanged (booster > logit > ratio_rule on PR-AUC; booster lowest 20:1 cost; logit highest 20:1 cost). Logit and booster PR-AUC are slightly higher than at 60 days; the ratio-rule PR-AUC is slightly lower. In the 2020-onward slice, 45-day fitted-model PR-AUC is actually lower than 60-day (logit 0.0414 vs 0.0525; booster 0.0513 vs 0.0813). None of this is a reason to switch the headline lag.

---

## 5. Official 2023 cases (facts only; protocol specified in 2026)

The case tables describe official Failures API events with `FAILDATE` in calendar year 2023, scored at the last eligible origin strictly before each `FAILDATE`, using already-locked models. **The protocol itself was written on 27 November 2026, after these events were already public.** That is a necessary caveat. The tables are a frozen-protocol description, not a prospectively designed 2023 test, and they are not a claim that a model “would have flagged” any named bank if the specification had been chosen after the fact.

The cleaned extract contains **five** official 2023 Failure events and **zero** 2023 Assistance events (the latest official Assistance years in the cleaned file are 2008–2009). The write-up’s 2023 table is therefore complete for failures; it does not explicitly say that no 2023 assistance events were present.

### 60-day lag (headline)

| NAME | CERT | FAILDATE | last_origin | report_date | days to fail | ratio_rule 20:1 | logit 20:1 (p) | LightGBM 20:1 (p) |
|---|---:|---|---|---|---:|---|---|---|
| SILICON VALLEY BANK | 24735 | 2023-03-10 | 2023-03-01 | 2022-12-31 | 9 | no | no (0.0029) | no (0.0001) |
| SIGNATURE BANK | 57053 | 2023-03-12 | 2023-03-01 | 2022-12-31 | 11 | no | no (0.0027) | no (0.0001) |
| FIRST REPUBLIC BANK | 59017 | 2023-05-01 | 2023-03-01 | 2022-12-31 | 61 | no | no (0.0030) | no (~0.00005) |
| HEARTLAND TRI-STATE BANK | 25851 | 2023-07-28 | 2023-05-30 | 2023-03-31 | 59 | no | no (0.0011) | no (0.0004) |
| CITIZENS BANK (Sac City, IA) | 8758 | 2023-11-03 | 2023-08-29 | 2023-06-30 | 66 | no | no (0.0031) | **yes (0.1071)** |

Under the 60-day lag, Silicon Valley Bank’s last eligible origin is only **9 days** before failure (2022Q4 Call Report availability date 2023-03-01). That is what the conservative lag produces; it is not an extra “early” warning.

Logit probabilities for all five banks are far below `τ = 1/21 ≈ 0.0476`. LightGBM is also far below threshold for the first four. The only 20:1 flag in this table is LightGBM on Citizens Bank (Sac City, IA) at 0.1071.

Signature Bank and First Republic have large raw ratio-rule scores (461.66 and 333.30). That is **not** a near-flag. At origin 2023-03-01 the ratio-rule score distribution is extremely heavy-tailed (median about 0.85, 90th percentile about 932, maximum about 10,956), and the training-only 20:1 cutoff flagged **no bank at that origin** (nor at any later confirmatory origin through 2025-08-29). The unlocked appearance of a large score should not be read as “the rule almost caught them.”

### 45-day lag (robustness only)

Last origins shift earlier (SVB/Signature/First Republic: 2023-02-14, 24–76 days before failure). **No model flagged any of the five banks at 20:1**, including Citizens Bank (LightGBM probability 0.0133, below 1/21). That lag difference is a robustness fact, not a reason to prefer either lag.

---

## 6. Test results

Command run as specified:

```bash
cd /workspace/portfolio_idea/fdic-failure-walkforward-eval && /workspace/portfolio_idea/.venv-fdic/bin/python -m pytest -q
```

**23 passed, 0 failed**, exit code 0. (A follow-up with a visible summary printed `23 passed in 0.87s`.) Tests use synthetic fixtures and do not require raw FDIC extracts. No test failure, and no protocol or result problem was hidden or “fixed” after the fact.

---

## 7. Data caveats (all still in force)

- **Revision risk.** BankFind / RISVIEW may include later revisions rather than as-filed vintages. The 60-day lag does not fix this.
- **Conservative 60-day lag.** Headline availability is `REPDTE + 60` calendar days, following historical simultaneous-release language; 45-day is robustness only.
- **Iran access untested.** Official API access was implemented from a computer outside Iran.
- **Overlapping windows.** Quarterly 365-day windows are not independent observations. PR-AUC is still the predeclared pooled metric. The 2,275 confirmatory “failures” are windowed bank-origins, not 2,275 distinct official failure events.
- **Not-yet-matured 2026 origins** (and the 60-day 2025-11-29 origin) were excluded from confirmatory metrics.
- **CERT-missing early failures were dropped and counted:** 488 of 4,117 Failures-API rows (independently recomputed with the project cleaner; 4,117 matches the manifest). Kept: 3,629 rows; 3,039 official Failure events and 590 Assistance events.
- **Sample starts in 2001.** This is not “all failures since 1934.”
- **Financials integrity.** `financials.csv` is 1,144,778 rows, 332,811,319 bytes, SHA-256 `1f6e551016808bbe9fed51551345f2e3cdd6ea06776ae2e11a2993f06423ad06`, matching `data/hashes/DOWNLOAD_MANIFEST.md`. `failures.csv` likewise matches (`ea08e3a1…4470`, 473,243 bytes).
- **Item-definition drift and missingness** are acknowledged in the write-up. The locked missingness rule is training-window only.
- **Ratio-rule IQR scaling** can produce extreme scores when a feature (for example brokered-deposit intensity) has a small training IQR. Combined with a training-only cost cutoff, that can yield long stretches of origins with zero flags, as seen from 2022-08-29 onward under the 60-day lag. That is a property of the locked rule, not a reason to retune it after seeing 2023.

---

## 8. Problems and residual notes (none hide a result mismatch)

1. **No numeric mismatch** between `methods_and_results.md`, the two JSON files, the 2023 CSVs, and an independent recompute from the score parquets. Confusion counts add up (TP + FN = 2,275; TP + FN + FP + TN = 702,773 at 60 days). Era slices also add up to the headline N and failure count.
2. **Write-up language is generally careful.** Two completeness gaps, not overclaims: (a) it does not explicitly say the protocol was specified in 2026 after 2023 was already public (it correctly refuses a “would have flagged” claim and says models were locked before case scores were inspected — a narrower statement); (b) it does not explicitly state that there were no 2023 Assistance events.
3. **Crisis-era concentration** of the headline PR-AUC is visible in the era tables and should be kept in mind when talking about “the” result.
4. The evaluate log shows the lag-60 panel/walk-forward header twice, consistent with a restart from a checkpoint; lag-60 and lag-45 both finished, and the written results are internally consistent.
5. Display rounding in the 2023 markdown table prints First Republic’s 60-day LightGBM probability as `0` (the CSV value is about `4.99e-5`). Immaterial to flags.
6. `FIRST_SLICE_PLAN.md` still opens as a plan “awaiting approval.” That is a historical planning document; it is not part of the confirmatory write-up.

No protocol choice (lag, horizon, features, cost ratio, model family) was changed after seeing results.

---

## 9. Publication status and recommendation

- **Nothing has been published or pushed.** There is no `.git` directory in the project or in `/workspace/portfolio_idea/`, and no GitHub remote was created as part of this review.
- The local review package is **ready for Navid to review**.
- **GitHub repository creation still needs Navid’s explicit approval after he has seen these results.** A weak or mixed result is a valid result and is not a reason to peek or retune.

Review package (source, tests, protocol, reports, figures, hashes, this note; **no** `data/raw`, **no** large financials, **no** virtualenv, **no** panel/score parquets):

- Folder: `/workspace/portfolio_idea/fdic-failure-walkforward-eval-review/`
- Zip: `/workspace/portfolio_idea/fdic-failure-walkforward-eval-review.zip`
- This note also lives at `/workspace/portfolio_idea/REVIEW.md`

Left out of the package because of size, with a pointer in `data/README.md` and hashes in `data/hashes/`: official raw extracts under `data/raw/` (including a 333 MB `financials.csv`) and derived panels/scores under `data/processed/` (about 31–134 MB each). Those files remain on the local project path for anyone who already has the run.
