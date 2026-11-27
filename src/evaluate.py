"""Run the frozen walk-forward evaluation and write reports."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, precision_recall_curve

from src.features import (
    apply_training_medians,
    build_feature_matrix,
    clean_financials,
    resolve_features_for_origin,
    training_medians,
)
from src.labels import clean_failures
from src.metrics import (
    average_decision_cost,
    bayes_threshold,
    decision_flags_from_proba,
    reliability_table,
    summarize_scores,
)
from src.models import BoosterModel, LogitModel, RatioRuleModel
from src.protocol import (
    FIRST_ORIGIN_DATE,
    HEADLINE_LAG_DAYS,
    HORIZON_DAYS,
    LOCKED_MODEL_FEATURES,
    PRIMARY_COST_RATIO,
    ROBUSTNESS_LAG_DAYS,
    SENSITIVITY_COST_RATIO,
)
from src.timing import era_label, parse_date
from src.walkforward import build_origin_panel, iter_walkforward_splits

MODEL_ORDER = ("ratio_rule", "logit", "booster")


def load_extracts(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    failures_path = data_dir / "failures.csv"
    financials_path = data_dir / "financials.csv"
    if not failures_path.exists() or not financials_path.exists():
        raise FileNotFoundError(
            f"Official extracts not found under {data_dir}. Run: python -m src.fetch"
        )
    failures_raw = pd.read_csv(failures_path, dtype=str, low_memory=False)
    financials_raw = pd.read_csv(financials_path, dtype={"CERT": "string", "REPDTE": "string", "RISDATE": "string"}, low_memory=False)
    failures, fail_counts = clean_failures(failures_raw)
    financials, fin_counts = clean_financials(financials_raw)
    meta = {"failure_counts": fail_counts, "financial_counts": fin_counts}
    return failures, financials, meta


def load_as_of_date(manifest_path: Path, fallback: Optional[str] = None) -> str:
    json_path = manifest_path.with_suffix(".json")
    if json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        return str(payload.get("as_of_date_utc") or payload["stamps"]["as_of_date_utc"])
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if "As-of date used" in line and ":" in line:
                return line.split(":")[-1].strip()
    if fallback:
        return fallback
    raise FileNotFoundError("Could not determine the predeclared as-of date from the download manifest.")


def _empty_score_frame(score: pd.DataFrame) -> pd.DataFrame:
    out = score[["CERT", "origin", "REPDTE", "y_failure", "assistance_in_window", "era"]].copy()
    for model in MODEL_ORDER:
        out[f"{model}_score"] = np.nan
        out[f"{model}_flag_20"] = np.nan
        out[f"{model}_flag_10"] = np.nan
    out["logit_proba"] = np.nan
    out["booster_proba"] = np.nan
    out["feature_notes"] = ""
    out["chosen_C"] = np.nan
    out["booster_params"] = ""
    return out


def evaluate_origin(
    train: pd.DataFrame,
    score: pd.DataFrame,
) -> pd.DataFrame:
    out = _empty_score_frame(score)
    if train.empty or score.empty or int(train["y_failure"].sum()) == 0:
        out["feature_notes"] = "insufficient_training"
        return out

    resolved, notes = resolve_features_for_origin(train, LOCKED_MODEL_FEATURES)
    note_text = json.dumps(notes)
    out["feature_notes"] = note_text
    medians = training_medians(train, resolved)
    train_imp = apply_training_medians(train, resolved, medians)
    score_imp = apply_training_medians(score, resolved, medians)

    # Ratio rule uses unimputed EQR/NAASSETR and optional BROR.
    ratio = RatioRuleModel(cost_ratio=PRIMARY_COST_RATIO)
    ratio.fit(train, train["y_failure"])
    ratio_10 = RatioRuleModel(cost_ratio=SENSITIVITY_COST_RATIO)
    ratio_10.fit(train, train["y_failure"])
    out["ratio_rule_score"] = ratio.score(score)
    out["ratio_rule_flag_20"] = ratio.predict_flag(score)
    out["ratio_rule_flag_10"] = ratio_10.predict_flag(score)

    logit = LogitModel(feature_list=resolved, cost_ratio=PRIMARY_COST_RATIO)
    logit.fit(train_imp, train_imp["y_failure"], origins=train_imp["origin"])
    proba = logit.predict_proba(score_imp)
    out["logit_proba"] = proba
    out["logit_score"] = proba
    out["logit_flag_20"] = decision_flags_from_proba(proba, PRIMARY_COST_RATIO)
    out["logit_flag_10"] = decision_flags_from_proba(proba, SENSITIVITY_COST_RATIO)
    out["chosen_C"] = logit.chosen_C_

    booster = BoosterModel(feature_list=resolved, cost_ratio=PRIMARY_COST_RATIO)
    booster.fit(train_imp, train_imp["y_failure"], origins=train_imp["origin"])
    bproba = booster.predict_proba(score_imp)
    out["booster_proba"] = bproba
    out["booster_score"] = bproba
    out["booster_flag_20"] = decision_flags_from_proba(bproba, PRIMARY_COST_RATIO)
    out["booster_flag_10"] = decision_flags_from_proba(bproba, SENSITIVITY_COST_RATIO)
    out["booster_params"] = json.dumps(booster.chosen_params_)
    return out


def run_walkforward(
    panel: pd.DataFrame,
    as_of_date: str,
    progress: bool = True,
    checkpoint_path: Optional[Path] = None,
) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    done_origins: set[pd.Timestamp] = set()
    if checkpoint_path is not None and checkpoint_path.exists():
        existing = pd.read_parquet(checkpoint_path)
        if len(existing):
            existing["origin"] = pd.to_datetime(existing["origin"])
            pieces.append(existing)
            done_origins = set(existing["origin"].unique())
            if progress:
                print(f"  resumed {len(done_origins)} origins from {checkpoint_path}", file=sys.stderr)
    score_origins = sorted(
        t for t in panel["origin"].dropna().unique() if pd.Timestamp(t) >= pd.Timestamp(FIRST_ORIGIN_DATE)
    )
    n_splits = len(score_origins)
    for i, (origin, train, score, confirmatory) in enumerate(
        iter_walkforward_splits(panel, as_of_date=as_of_date), start=1
    ):
        if origin in done_origins:
            continue
        if progress:
            print(
                f"  origin {origin.date()}  train={len(train):,} "
                f"(pos={int(train['y_failure'].sum())})  score={len(score):,}  "
                f"{'confirmatory' if confirmatory else 'not-yet-matured'}  [{i}/{n_splits}]",
                file=sys.stderr,
                flush=True,
            )
        scored = evaluate_origin(train, score)
        scored["is_confirmatory"] = confirmatory
        pieces.append(scored)
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            pd.concat(pieces, ignore_index=True).to_parquet(checkpoint_path, index=False)
    if not pieces:
        return pd.DataFrame()
    return pd.concat(pieces, ignore_index=True)


def metric_block(frame: pd.DataFrame, model: str, cost_ratio: float) -> dict[str, Any]:
    col = f"{model}_score"
    flag_col = f"{model}_flag_20" if cost_ratio == PRIMARY_COST_RATIO else f"{model}_flag_10"
    has_prob = model in {"logit", "booster"}
    proba = frame[f"{model}_proba"] if has_prob and f"{model}_proba" in frame.columns else None
    usable = frame.loc[frame[col].notna()].copy()
    flags = usable[flag_col] if flag_col in usable.columns else None
    summary = summarize_scores(
        usable["y_failure"],
        usable[col],
        flags=flags,
        proba=proba.loc[usable.index] if proba is not None else None,
        cost_ratio=cost_ratio,
        has_probability=has_prob,
    )
    summary["model"] = model
    return summary


def summarize_all(scores: pd.DataFrame) -> dict[str, Any]:
    confirmatory = scores.loc[scores["is_confirmatory"]].copy()
    overall = {}
    for model in MODEL_ORDER:
        overall[model] = {
            "cost_20": metric_block(confirmatory, model, PRIMARY_COST_RATIO),
            "cost_10": metric_block(confirmatory, model, SENSITIVITY_COST_RATIO),
        }
    eras = {}
    for era, group in confirmatory.groupby("era", dropna=False):
        eras[str(era)] = {model: metric_block(group, model, PRIMARY_COST_RATIO) for model in MODEL_ORDER}
    return {
        "n_confirmatory_rows": int(len(confirmatory)),
        "n_confirmatory_positives": int(confirmatory["y_failure"].sum()) if len(confirmatory) else 0,
        "n_confirmatory_origins": int(confirmatory["origin"].nunique()) if len(confirmatory) else 0,
        "overall": overall,
        "eras": eras,
    }


def case_table_2023(scores: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    events = failures.loc[
        (failures["RESTYPE"].isin(["Failure", "Assistance"]))
        & (failures["FAILDATE"] >= pd.Timestamp("2023-01-01"))
        & (failures["FAILDATE"] <= pd.Timestamp("2023-12-31"))
    ].copy()
    if events.empty or scores.empty:
        return pd.DataFrame()
    rows = []
    for ev in events.itertuples(index=False):
        cert = ev.CERT
        fail = pd.Timestamp(ev.FAILDATE)
        prior = scores.loc[(scores["CERT"] == cert) & (scores["origin"] < fail)]
        if prior.empty:
            rows.append(
                {
                    "CERT": cert,
                    "NAME": getattr(ev, "NAME", None),
                    "RESTYPE": ev.RESTYPE,
                    "FAILDATE": fail.date().isoformat(),
                    "last_origin": None,
                    "note": "no eligible origin strictly before FAILDATE in the score file",
                }
            )
            continue
        last = prior.sort_values("origin").iloc[-1]
        rec = {
            "CERT": cert,
            "NAME": getattr(ev, "NAME", None),
            "CITYST": getattr(ev, "CITYST", None),
            "RESTYPE": ev.RESTYPE,
            "RESTYPE1": getattr(ev, "RESTYPE1", None),
            "FAILDATE": fail.date().isoformat(),
            "last_origin": pd.Timestamp(last["origin"]).date().isoformat(),
            "report_date": pd.Timestamp(last["REPDTE"]).date().isoformat() if pd.notna(last["REPDTE"]) else None,
            "days_from_origin_to_fail": int((fail - pd.Timestamp(last["origin"])).days),
            "y_failure_at_that_origin": int(last["y_failure"]),
            "is_confirmatory_origin": bool(last["is_confirmatory"]),
        }
        for model in MODEL_ORDER:
            rec[f"{model}_score"] = last.get(f"{model}_score")
            rec[f"{model}_flag_20"] = last.get(f"{model}_flag_20")
            rec[f"{model}_flag_10"] = last.get(f"{model}_flag_10")
        rec["logit_proba"] = last.get("logit_proba")
        rec["booster_proba"] = last.get("booster_proba")
        rows.append(rec)
    return pd.DataFrame(rows)


def plot_pr_curves(confirmatory: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    plotted = False
    for model, label in (
        ("ratio_rule", "Ratio rule"),
        ("logit", "L2 logistic"),
        ("booster", "LightGBM"),
    ):
        subset = confirmatory.loc[confirmatory[f"{model}_score"].notna()]
        if subset.empty or subset["y_failure"].nunique() < 2:
            continue
        PrecisionRecallDisplay.from_predictions(
            subset["y_failure"],
            subset[f"{model}_score"],
            name=label,
            ax=ax,
        )
        plotted = True
    if plotted:
        prevalence = confirmatory["y_failure"].mean()
        ax.axhline(prevalence, linestyle="--", linewidth=1, color="grey", label=f"prevalence={prevalence:.4f}")
        ax.set_title(title)
        ax.legend(loc="best")
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(confirmatory: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="perfect")
    for model, label in (("logit", "L2 logistic"), ("booster", "LightGBM")):
        subset = confirmatory.loc[confirmatory[f"{model}_proba"].notna()]
        if subset.empty:
            continue
        table = reliability_table(subset["y_failure"], subset[f"{model}_proba"], n_bins=10)
        ax.plot(table["mean_predicted"], table["mean_observed"], marker="o", label=label)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed failure frequency")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def metrics_markdown_table(summaries: dict[str, dict[str, Any]], cost_key: str = "cost_20") -> str:
    lines = [
        "| Model | N | Failures | Prevalence | PR-AUC | ROC-AUC (secondary) | Avg. decision cost | Flags (TP / FN / FP / TN) | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for model in MODEL_ORDER:
        block = summaries[model][cost_key] if cost_key in summaries[model] else summaries[model]
        flags = (
            f"{_fmt(block.get('dec_tp'))} / {_fmt(block.get('dec_fn'))} / "
            f"{_fmt(block.get('dec_fp'))} / {_fmt(block.get('dec_tn'))}"
        )
        lines.append(
            "| {model} | {n} | {npos} | {prev} | {pr} | {roc} | {cost} | {flags} | {ece} |".format(
                model=model,
                n=_fmt(block.get("n"), 0) if False else (f"{block.get('n'):,}" if block.get("n") is not None else "n/a"),
                npos=_fmt(block.get("n_pos")),
                prev=_fmt(block.get("prevalence"), 6),
                pr=_fmt(block.get("pr_auc")),
                roc=_fmt(block.get("roc_auc")),
                cost=_fmt(block.get("avg_decision_cost")),
                flags=flags,
                ece=_fmt(block.get("ece")),
            )
        )
    return "\n".join(lines)


def write_methods_and_results(
    path: Path,
    lag_results: dict[int, dict[str, Any]],
    access_ok: bool,
    access_note: str,
    data_meta: dict[str, Any],
    as_of_date: str,
    amendments: list[str],
) -> None:
    headline = lag_results.get(HEADLINE_LAG_DAYS, {})
    robust = lag_results.get(ROBUSTNESS_LAG_DAYS, {})
    lines = [
        "# Methods and results",
        "",
        "Working title: *A Pre-Registered Walk-Forward Evaluation of Early-Warning Signals for U.S. FDIC-Insured Bank Failures*.",
        "",
        f"As-of date (UTC, from the official retrieval manifest): **{as_of_date}**. Times below that do not already carry a zone are in Asia/Tehran unless labeled otherwise.",
        "",
        "This write-up reports a single frozen confirmatory evaluation. The protocol was locked in `PRE_REGISTRATION.md` before confirmatory model fitting and before inspection of later-year case outcomes. A weak or negative result is a valid result.",
        "",
        "## What was predeclared",
        "",
        "- Official FDIC BankFind Failures and Financials APIs; no unofficial scrape, Kaggle dump, or paid vendor.",
        "- Primary label: official `RESTYPE = Failure` with `FAILDATE` strictly after origin `T` and on or before `T + 365` calendar days. Assistance is tabulated separately and is not mixed into the primary label.",
        "- Headline availability rule: `availability_date = REPDTE + 60` calendar days. The 45-day lag is a predeclared robustness check, not a number chosen after seeing results.",
        "- Expanding-window walk-forward. Train only on earlier, already-matured examples. Confirmatory metrics only from origins whose 365-day windows have matured by the as-of date. Financials begin in 1992Q1; confirmatory origins begin in 2001. Pre-2001 origins are training history only.",
        "- Models, in order: a CAMELS-style ratio rule (`risk_score = -z_EQR + z_NAASSETR + 0.5 * z_BROR`); L2 logistic regression; one LightGBM comparator (CPU).",
        "- Primary metric: PR-AUC. Calibration for the two probability models. Decision metric under a labeled 20:1 cost scenario (`τ = 1/21` for probability models). 10:1 is a sensitivity only.",
        "- `COST`, `QBFDEP`, and `QBFASSET` are never features.",
        "",
        "Cole and White (2012) is a scientific ancestor to cite. Their tables and findings are not this project’s results.",
        "",
        "## Data actually used",
        "",
        access_note,
        "",
    ]
    if access_ok:
        fc = data_meta.get("failure_counts", {})
        fn = data_meta.get("financial_counts", {})
        lines.extend(
            [
                f"- Failures extract after CERT cleaning: {fc.get('n_kept')} of {fc.get('n_raw')} rows kept; {fc.get('n_dropped_missing_cert')} dropped for missing CERT; {fc.get('n_primary_failure_events')} official Failure events; {fc.get('n_assistance_events')} Assistance events.",
                f"- Financials extract after cleaning: {fn.get('n_kept')} of {fn.get('n_raw')} rows kept; {fn.get('n_dropped_identical_duplicates')} identical CERT+REPDTE duplicates dropped; {fn.get('n_dropped_conflicting_duplicates')} conflicting duplicates dropped.",
                "",
            ]
        )
    lines.extend(["## Headline results (60-day availability lag)", ""])
    if access_ok and headline:
        summ = headline["summary"]
        lines.extend(
            [
                f"Confirmatory bank-origins: **{summ['n_confirmatory_rows']:,}** from **{summ['n_confirmatory_origins']}** origins, of which **{summ['n_confirmatory_positives']:,}** are primary failures in the 365-day window (overlapping windows mean one official failure can appear under more than one origin).",
                "",
                "### Primary 20:1 cost scenario",
                "",
                metrics_markdown_table(summ["overall"], "cost_20"),
                "",
                "### 10:1 sensitivity (not used to choose the headline)",
                "",
                metrics_markdown_table(summ["overall"], "cost_10"),
                "",
                "### Era slices (descriptive only)",
                "",
            ]
        )
        for era, block in summ["eras"].items():
            lines.extend([f"#### {era}", "", metrics_markdown_table({m: {"cost_20": block[m]} for m in MODEL_ORDER}, "cost_20"), ""])
        lines.extend(["Plain-language reading of the 60-day run:", "", headline.get("reading", ""), ""])
    else:
        lines.append("The 60-day confirmatory evaluation was not run on official data.")
        lines.append("")

    lines.extend(["## Robustness check (45-day availability lag)", ""])
    if access_ok and robust:
        summ = robust["summary"]
        lines.extend(
            [
                "These numbers are reported because they were predeclared. They were not used to replace the 60-day headline lag.",
                "",
                f"Confirmatory bank-origins: **{summ['n_confirmatory_rows']:,}** from **{summ['n_confirmatory_origins']}** origins, of which **{summ['n_confirmatory_positives']:,}** are primary failures in the window.",
                "",
                "### Primary 20:1 cost scenario",
                "",
                metrics_markdown_table(summ["overall"], "cost_20"),
                "",
                "Plain-language reading of the 45-day run:",
                "",
                robust.get("reading", ""),
                "",
            ]
        )
    else:
        lines.append("The 45-day robustness evaluation was not run on official data.")
        lines.append("")

    lines.extend(["## Official 2023 cases under the locked models", ""])
    if access_ok and headline.get("cases_md"):
        lines.extend(
            [
                "The following table describes official Failures API events with `FAILDATE` in calendar year 2023, scored at the last eligible origin strictly before each `FAILDATE`, using the already-locked models. This is a case description, not a claim that a model “would have flagged” a named bank if the specification had been chosen after 2023.",
                "",
                headline["cases_md"],
                "",
                headline.get("cases_reading", ""),
                "",
            ]
        )
        if robust.get("cases_md"):
            lines.extend(["45-day lag case table (robustness only):", "", robust["cases_md"], ""])
    else:
        lines.append("2023 case scores are not available because official data were not evaluated.")
        lines.append("")

    lines.extend(
        [
            "## Limits",
            "",
            "- BankFind / RISVIEW is a later research extract and may include revisions rather than as-filed values. The 60-day lag does not fix this.",
            "- Item definitions drift. A field can be missing or differently defined in part of the sample; the locked missingness rule drops or substitutes inside a training window rather than inventing a long history.",
            "- Failures without CERT are dropped and counted. The sample is a modern 2001-start walk-forward, not “since 1934.”",
            "- Overlapping quarterly 365-day windows mean confirmatory observations are not independent. PR-AUC is still the predeclared pooled metric.",
            "- The 20:1 cost numbers are a labeled student scenario. They are not recoverable cash, not FDIC P&L, and not a recommended supervisory rule.",
            "- Access to `api.fdic.gov` was implemented from a computer outside Iran and is untested from the author’s network in Iran.",
            "- This is not a trading strategy and not an official FDIC or FFIEC tool.",
            "",
            "## Protocol amendments",
            "",
        ]
    )
    if amendments:
        lines.extend(f"- {item}" for item in amendments)
    else:
        lines.append("None.")
    lines.extend(
        [
            "",
            "## Assistance",
            "",
            "Implementation assistance from a coding agent was used to write evaluation code, tests, and this write-up under the frozen, human-approved protocol.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def format_cases_markdown(cases: pd.DataFrame) -> str:
    if cases is None or cases.empty:
        return "No official 2023 Failure or Assistance events were found in the cleaned Failures extract."
    cols = [
        "NAME",
        "CERT",
        "RESTYPE",
        "FAILDATE",
        "last_origin",
        "report_date",
        "days_from_origin_to_fail",
        "ratio_rule_score",
        "ratio_rule_flag_20",
        "logit_proba",
        "logit_flag_20",
        "booster_proba",
        "booster_flag_20",
    ]
    present = [c for c in cols if c in cases.columns]
    shown = cases[present].copy()
    for c in shown.columns:
        if shown[c].dtype.kind == "f":
            shown[c] = shown[c].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    return shown.to_markdown(index=False)


def plain_reading(summary: dict[str, Any], lag: int) -> str:
    parts = []
    prev = None
    for model in MODEL_ORDER:
        block = summary["overall"][model]["cost_20"]
        pr = block.get("pr_auc")
        cost = block.get("avg_decision_cost")
        prev = block.get("prevalence")
        parts.append(
            f"The **{model}** confirmatory PR-AUC was {_fmt(pr)} "
            f"(secondary ROC-AUC {_fmt(block.get('roc_auc'))}), "
            f"with average 20:1 decision cost {_fmt(cost)} per scored bank-origin."
        )
    prevalence_text = (
        f"Failures in a 365-day window are rare in this pooled sample (prevalence {_fmt(prev, 6)}). "
        "A PR-AUC only slightly above prevalence is a weak ranking result; a clear gap above prevalence is a stronger one. "
    )
    comparison = " ".join(parts)
    return (
        f"Under the locked {lag}-day availability lag, confirmatory metrics were computed on "
        f"{summary['n_confirmatory_rows']:,} bank-origins "
        f"({summary['n_confirmatory_positives']:,} windowed primary failures). "
        + prevalence_text
        + comparison
        + " These figures are not a trading result and not a claim about recoverable loss."
    )


def cases_reading(cases: pd.DataFrame) -> str:
    if cases is None or cases.empty:
        return "No official 2023 events were available to describe."
    failures = cases.loc[cases["RESTYPE"] == "Failure"] if "RESTYPE" in cases.columns else cases
    if failures.empty:
        return "The official 2023 events in the extract were assistance transactions, tabulated separately from the primary failure label."
    flagged = []
    mixed = False
    for _, row in failures.iterrows():
        name = row.get("NAME") or f"CERT {row.get('CERT')}"
        flags = []
        for model, col in (
            ("ratio rule", "ratio_rule_flag_20"),
            ("logit", "logit_flag_20"),
            ("LightGBM", "booster_flag_20"),
        ):
            value = row.get(col)
            if pd.notna(value):
                flags.append(f"{model} {'flagged' if int(value) == 1 else 'did not flag'} at 20:1")
        flagged.append(f"{name} (FAILDATE {row.get('FAILDATE')}, last origin {row.get('last_origin')}): " + "; ".join(flags) + ".")
        values = [row.get(c) for c in ("ratio_rule_flag_20", "logit_flag_20", "booster_flag_20")]
        finite = [int(v) for v in values if pd.notna(v)]
        if finite and (0 in finite) and (1 in finite):
            mixed = True
    text = " ".join(flagged)
    if mixed or (len(failures) > 1):
        text += (
            " This is a description of scores under models locked before these case outcomes were inspected. "
            "It is not a claim that a model “would have flagged” any named 2023 failure if the specification had been chosen after the fact."
        )
        if mixed:
            text += " Results across the 2023 official failures are mixed or model-dependent, and should be read that way."
    return text


def run_one_lag(
    financials: pd.DataFrame,
    failures: pd.DataFrame,
    lag_days: int,
    as_of_date: str,
    out_dir: Path,
    processed_dir: Path,
) -> dict[str, Any]:
    print(f"Building origin panel for lag={lag_days}…", file=sys.stderr)
    panel = build_origin_panel(financials, failures, lag_days=lag_days, as_of_date=as_of_date)
    processed_dir.mkdir(parents=True, exist_ok=True)
    panel_path = processed_dir / f"origin_panel_lag{lag_days}.parquet"
    panel.to_parquet(panel_path, index=False)
    print(f"  panel rows={len(panel):,} origins={panel['origin'].nunique()}", file=sys.stderr)
    print(f"Walk-forward lag={lag_days}…", file=sys.stderr)
    scores_path = processed_dir / f"scores_lag{lag_days}.parquet"
    scores = run_walkforward(
        panel,
        as_of_date=as_of_date,
        checkpoint_path=processed_dir / f"scores_lag{lag_days}_partial.parquet",
    )
    scores.to_parquet(scores_path, index=False)
    summary = summarize_all(scores)
    cases = case_table_2023(scores, failures)
    cases_path = out_dir / f"tables_2023_cases_lag{lag_days}.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not cases.empty:
        cases.to_csv(cases_path, index=False)
    confirmatory = scores.loc[scores["is_confirmatory"]]
    plot_pr_curves(
        confirmatory,
        out_dir / "figures" / f"pr_curve_lag{lag_days}.png",
        f"Precision-recall, confirmatory origins, {lag_days}-day lag",
    )
    plot_calibration(
        confirmatory,
        out_dir / "figures" / f"calibration_lag{lag_days}.png",
        f"Calibration, confirmatory origins, {lag_days}-day lag",
    )
    try:
        cases_md = format_cases_markdown(cases)
    except Exception:
        # Fallback if tabulate is not installed.
        cases_md = cases.to_string(index=False) if cases is not None and not cases.empty else "No official 2023 cases."
    return {
        "lag_days": lag_days,
        "panel_path": str(panel_path),
        "scores_path": str(scores_path),
        "n_panel": int(len(panel)),
        "summary": summary,
        "cases": cases.to_dict(orient="records") if cases is not None and not cases.empty else [],
        "cases_md": cases_md,
        "reading": plain_reading(summary, lag_days),
        "cases_reading": cases_reading(cases),
    }


def amendments_from_prereg(prereg: Path) -> list[str]:
    if not prereg.exists():
        return []
    text = prereg.read_text(encoding="utf-8")
    if "## 10. Amendments" not in text:
        return []
    tail = text.split("## 10. Amendments", 1)[1].strip()
    items = [line.strip() for line in tail.splitlines() if line.strip().startswith("**Amendment") or line.strip().startswith("- ")]
    if "None at the time" in tail and not items:
        return []
    # Return amendment paragraphs.
    paras = [p.strip() for p in tail.split("\n\n") if p.strip() and not p.strip().startswith("None at the time")]
    return paras


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the frozen walk-forward evaluation.")
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--manifest", type=Path, default=Path("data/hashes/DOWNLOAD_MANIFEST.md"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--lags", default="60,45")
    parser.add_argument("--as-of", dest="as_of", default=None)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    lags = [int(x) for x in args.lags.split(",") if x.strip()]
    prereg = Path("PRE_REGISTRATION.md")
    try:
        failures, financials, data_meta = load_extracts(args.data)
        as_of = args.as_of or load_as_of_date(args.manifest)
        access_ok = True
        access_note = (
            f"Official extracts were loaded from `{args.data}`. "
            f"The confirmatory as-of date is {as_of} (UTC calendar date from the download manifest)."
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        access_ok = False
        access_note = f"Official extracts were not available: {exc}"
        data_meta = {}
        as_of = args.as_of or date.today().isoformat()
        lag_results: dict[int, dict[str, Any]] = {}
        write_methods_and_results(
            args.out / "methods_and_results.md",
            lag_results,
            access_ok=False,
            access_note=access_note,
            data_meta=data_meta,
            as_of_date=as_of,
            amendments=amendments_from_prereg(prereg),
        )
        return 2

    lag_results = {}
    for lag in lags:
        lag_results[lag] = run_one_lag(
            financials,
            failures,
            lag,
            as_of,
            args.out,
            args.processed,
        )
        (args.out / f"results_lag{lag}.json").write_text(
            json.dumps({k: v for k, v in lag_results[lag].items() if k not in {"cases"}}, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
    write_methods_and_results(
        args.out / "methods_and_results.md",
        lag_results,
        access_ok=True,
        access_note=access_note,
        data_meta=data_meta,
        as_of_date=as_of,
        amendments=amendments_from_prereg(prereg),
    )
    print(f"Wrote {args.out / 'methods_and_results.md'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
