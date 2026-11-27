"""Official no-key FDIC BankFind client: pagination, pauses, hashes, no vendoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from src.protocol import (
    FAILURE_FETCH_FIELDS,
    FINANCIAL_FETCH_FIELDS,
    FIRST_FINANCIALS_REPDTE,
)

FAILURES_URL = "https://api.fdic.gov/banks/failures"
FINANCIALS_URL = "https://api.fdic.gov/banks/financials"
DOCS_URL = "https://api.fdic.gov/banks/docs/"
USER_AGENT = (
    "fdic-failure-walkforward-eval/0.1 "
    "(student portfolio research; official no-key BankFind client; polite pagination)"
)
DEFAULT_LIMIT = 10000
# Observed x-ratelimit-limit: 20; window was not named. Pause conservatively.
DEFAULT_PAUSE_SECONDS = 3.5
MAX_RETRIES = 6
RETRY_STATUS = {429, 500, 502, 503, 504}

TEHRAN = ZoneInfo("Asia/Tehran")


class OfficialApiError(RuntimeError):
    """Raised when the official API cannot be used. Do not switch data sources."""


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return session


def _pause(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def request_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    pause_seconds: float = DEFAULT_PAUSE_SECONDS,
) -> tuple[dict[str, Any], requests.Response]:
    last_error: Optional[Exception] = None
    delay = pause_seconds
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(url, params=params, timeout=120)
            if response.status_code in RETRY_STATUS:
                retry_after = response.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
                print(
                    f"  HTTP {response.status_code} from {url}; retry {attempt}/{MAX_RETRIES} after {wait:.1f}s",
                    file=sys.stderr,
                )
                _pause(wait)
                delay = min(delay * 2, 60.0)
                last_error = OfficialApiError(f"HTTP {response.status_code}: {response.text[:300]}")
                continue
            if response.status_code != 200:
                raise OfficialApiError(
                    f"Official API returned HTTP {response.status_code} for {url}: {response.text[:500]}"
                )
            _pause(pause_seconds)
            return response.json(), response
        except requests.RequestException as exc:
            last_error = OfficialApiError(f"Official API request failed: {exc}")
            print(f"  request error ({exc}); retry {attempt}/{MAX_RETRIES}", file=sys.stderr)
            _pause(delay)
            delay = min(delay * 2, 60.0)
    raise last_error or OfficialApiError(f"Official API request failed for {url}")


def unwrap_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("data") or []
    out: list[dict[str, Any]] = []
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("data"), dict):
            out.append(row["data"])
        elif isinstance(row, dict):
            out.append(row)
    return out


def paginate(
    session: requests.Session,
    url: str,
    fields: tuple[str, ...] | list[str],
    filters: Optional[str] = None,
    sort_by: Optional[str] = None,
    limit: int = DEFAULT_LIMIT,
    pause_seconds: float = DEFAULT_PAUSE_SECONDS,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    offset = 0
    records: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    headers: dict[str, str] = {}
    total: Optional[int] = None
    while True:
        params: dict[str, Any] = {
            "fields": ",".join(fields),
            "limit": int(limit),
            "offset": int(offset),
            "format": "json",
        }
        if filters:
            params["filters"] = filters
        if sort_by:
            params["sort_by"] = sort_by
        payload, response = request_json(session, url, params, pause_seconds=pause_seconds)
        headers = {k.lower(): v for k, v in response.headers.items()}
        meta = payload.get("meta") or meta
        total = int(meta.get("total", total or 0))
        page = unwrap_records(payload)
        records.extend(page)
        print(
            f"  fetched {len(records)}" + (f" / {total}" if total else "") + f" (offset={offset})",
            file=sys.stderr,
        )
        if not page:
            break
        offset += len(page)
        if total is not None and offset >= total:
            break
        if len(page) < limit:
            break
    return records, meta, headers


def quarter_end_dates(start: date = FIRST_FINANCIALS_REPDTE, end: Optional[date] = None) -> list[date]:
    if end is None:
        end = datetime.now(timezone.utc).date()
    dates: list[date] = []
    year, q = start.year, (start.month - 1) // 3 + 1
    # Snap to the quarter that contains start (1992Q1 = 31 March 1992).
    while True:
        month = q * 3
        if month == 3:
            d = date(year, 3, 31)
        elif month == 6:
            d = date(year, 6, 30)
        elif month == 9:
            d = date(year, 9, 30)
        else:
            d = date(year, 12, 31)
        if d >= start:
            if d > end:
                break
            dates.append(d)
        q += 1
        if q > 4:
            q = 1
            year += 1
        if year > end.year + 1:
            break
    return dates


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def records_to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    return pd.json_normalize(records)


def fetch_failures(
    session: requests.Session,
    dest: Path,
    pause_seconds: float,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, str]]:
    print("Fetching official Failures API…", file=sys.stderr)
    records, meta, headers = paginate(
        session,
        FAILURES_URL,
        FAILURE_FETCH_FIELDS,
        sort_by="FAILDATE",
        pause_seconds=pause_seconds,
    )
    frame = records_to_frame(records)
    path = dest / "failures.csv"
    write_dataframe(frame, path)
    return frame, meta, headers


def fetch_financials(
    session: requests.Session,
    dest: Path,
    pause_seconds: float,
    start: date = FIRST_FINANCIALS_REPDTE,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, str]]:
    print("Fetching official Financials API from 1992Q1 onward…", file=sys.stderr)
    quarters_dir = dest / "financials_quarters"
    quarters_dir.mkdir(parents=True, exist_ok=True)
    parts: list[pd.DataFrame] = []
    metas: list[dict[str, Any]] = []
    last_headers: dict[str, str] = {}
    # First, a tiny smoke query is already done by the caller if needed.
    for q in quarter_end_dates(start=start):
        stamp = q.strftime("%Y%m%d")
        q_path = quarters_dir / f"financials_{stamp}.csv"
        filters = f"REPDTE:{stamp}"
        if q_path.exists() and q_path.stat().st_size > 0:
            part = pd.read_csv(q_path, dtype={"CERT": "string", "REPDTE": "string", "RISDATE": "string"})
            print(f"  reuse cached {q_path.name} ({len(part)} rows)", file=sys.stderr)
        else:
            print(f"  quarter {stamp}…", file=sys.stderr)
            records, meta, headers = paginate(
                session,
                FINANCIALS_URL,
                FINANCIAL_FETCH_FIELDS,
                filters=filters,
                sort_by="CERT",
                pause_seconds=pause_seconds,
            )
            last_headers = headers
            metas.append({"repdte": stamp, "meta": meta, "n": len(records)})
            part = records_to_frame(records)
            write_dataframe(part, q_path)
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    write_dataframe(frame, dest / "financials.csv")
    return frame, metas, last_headers


def now_stamps() -> dict[str, str]:
    utc = datetime.now(timezone.utc)
    tehran = utc.astimezone(TEHRAN)
    return {
        "retrieval_utc": utc.replace(microsecond=0).isoformat(),
        "retrieval_asia_tehran": tehran.replace(microsecond=0).isoformat(),
        "as_of_date_utc": utc.date().isoformat(),
        "as_of_date_asia_tehran": tehran.date().isoformat(),
    }


def write_manifest(
    manifest_path: Path,
    dest: Path,
    stamps: dict[str, str],
    failures_meta: dict[str, Any],
    failures_headers: dict[str, str],
    financials_metas: list[dict[str, Any]],
    financials_headers: dict[str, str],
    n_failures: int,
    n_financials: int,
) -> Path:
    files = []
    for path in sorted(dest.rglob("*")):
        if path.is_file() and path.suffix in {".csv", ".json"}:
            files.append(
                {
                    "path": str(path.relative_to(dest.parent.parent) if dest.parent.name == "data" else path),
                    "relative_to_dest": str(path.relative_to(dest)),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
            )
    # Prefer paths relative to the repo root when possible.
    manifest = {
        "source": "Official FDIC BankFind Failures and Financials APIs",
        "documentation": DOCS_URL,
        "failures_url": FAILURES_URL,
        "financials_url": FINANCIALS_URL,
        "attribution": (
            "Data are official public records of the FDIC. This project is not affiliated "
            "with or endorsed by the FDIC or the FFIEC. No agency seals are used. "
            "This project does not claim worldwide CC0 status for the data."
        ),
        **stamps,
        "n_failures_rows": n_failures,
        "n_financials_rows": n_financials,
        "failures_meta": failures_meta,
        "rate_limit_header_failures": {
            k: v for k, v in failures_headers.items() if "rate" in k or "retry" in k
        },
        "rate_limit_header_financials": {
            k: v for k, v in financials_headers.items() if "rate" in k or "retry" in k
        },
        "financials_quarters": financials_metas,
        "files": files,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_json = manifest_path.with_suffix(".json")
    manifest_json.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")

    lines = [
        "# Official FDIC BankFind download manifest",
        "",
        f"- Retrieval (UTC): {stamps['retrieval_utc']}",
        f"- Retrieval (Asia/Tehran): {stamps['retrieval_asia_tehran']}",
        f"- As-of date used for confirmatory windows (UTC calendar date): {stamps['as_of_date_utc']}",
        f"- As-of date in Asia/Tehran: {stamps['as_of_date_asia_tehran']}",
        f"- Failures URL: {FAILURES_URL}",
        f"- Financials URL: {FINANCIALS_URL}",
        f"- Documentation: {DOCS_URL}",
        f"- Failures rows: {n_failures}",
        f"- Financials rows (1992Q1 onward): {n_financials}",
        "",
        "Data are official public records of the FDIC. They are not this project's unique product.",
        "No endorsement is claimed. No agency seals are used. No worldwide CC0 claim is made.",
        "",
        "## SHA-256",
        "",
    ]
    for item in files:
        lines.append(f"- `{item['relative_to_dest']}`  `{item['sha256']}`  ({item['bytes']} bytes)")
    lines.append("")
    manifest_path.write_text("\n".join(lines), encoding="utf-8")
    return manifest_path


def fetch_all(
    dest: Path,
    manifest_path: Path,
    pause_seconds: float = DEFAULT_PAUSE_SECONDS,
) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=True)
    stamps = now_stamps()
    session = _session()
    # Access smoke test only (limit=1). Do not inspect confirmatory-year case results here.
    print("Smoke-testing official API access (limit=1)…", file=sys.stderr)
    try:
        request_json(session, FAILURES_URL, {"fields": "CERT,FAILDATE", "limit": 1}, pause_seconds=pause_seconds)
        request_json(
            session,
            FINANCIALS_URL,
            {"fields": "CERT,REPDTE,EQR", "filters": "REPDTE:19920331", "limit": 1},
            pause_seconds=pause_seconds,
        )
    except OfficialApiError as exc:
        raise OfficialApiError(
            "Official API access failed. Stopping without switching to an unofficial scrape, "
            f"a Kaggle dump, or a paid vendor. Underlying error: {exc}"
        ) from exc

    failures, failures_meta, failures_headers = fetch_failures(session, dest, pause_seconds)
    financials, financials_metas, financials_headers = fetch_financials(session, dest, pause_seconds)
    write_manifest(
        manifest_path,
        dest,
        stamps,
        failures_meta,
        failures_headers,
        financials_metas,
        financials_headers,
        n_failures=len(failures),
        n_financials=len(financials),
    )
    (dest / "fetch_meta.json").write_text(
        json.dumps({"stamps": stamps, "failures_meta": failures_meta, "n_failures": len(failures), "n_financials": len(financials)}, indent=2, default=str)
        + "\n",
        encoding="utf-8",
    )
    return {
        "stamps": stamps,
        "n_failures": len(failures),
        "n_financials": len(financials),
        "manifest": str(manifest_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch official FDIC BankFind Failures and Financials extracts."
    )
    parser.add_argument("--dest", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/hashes/DOWNLOAD_MANIFEST.md"))
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE_SECONDS)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = fetch_all(args.dest, args.manifest, pause_seconds=args.pause)
    except OfficialApiError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
