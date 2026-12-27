"""Reuse completed MOEX candle history across analysis runs."""

import gzip
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import requests

MOEX_RETRY_STATUSES = {408, 429, 500, 502, 503, 504}


def is_transient_moex_error(exc):
    if isinstance(exc, requests.HTTPError):
        return exc.response is not None and exc.response.status_code in MOEX_RETRY_STATUSES
    return isinstance(exc, (requests.Timeout, requests.ConnectionError)) and not isinstance(
        exc, requests.exceptions.SSLError
    )


def load_candles(
    get, url, start, end, *, paginate, archive=False, on_refresh_failure=None, cache_dir=Path(".moex-candles")
):
    start_day, end_day = date.fromisoformat(start), date.fromisoformat(end)
    key = hashlib.sha256(f"{url}\n{start}".encode()).hexdigest()
    path = cache_dir / f"{key}.json.gz"
    cached = pd.DataFrame()
    cached_through = None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            payload = json.load(file)
        cached_through = date.fromisoformat(payload["through"])
        cached = pd.DataFrame(payload["rows"], columns=payload["columns"])
        cached["begin"] = pd.to_datetime(cached["begin"])
    except FileNotFoundError:
        pass
    except (OSError, EOFError, ValueError, KeyError, TypeError):
        cached = pd.DataFrame()
        cached_through = None

    if not cached.empty:
        last = cached["begin"].max().date()
        if last >= end_day or (archive and cached_through >= end_day):
            return cached.loc[cached["begin"].dt.date <= end_day].copy()
        # Refresh the tail as well as the missing dates.
        start_day = max(start_day, last - timedelta(days=7))

    pages = []
    offset = 0
    last_first = None
    while True:
        params = {"from": start_day.isoformat(), "till": end, "interval": 24}
        if paginate:
            params.update(start=offset, limit=500)
        try:
            response = get(url, params=params)
        except requests.RequestException as exc:
            if on_refresh_failure is None or not is_transient_moex_error(exc):
                raise
            # Discard all pages from the failed refresh and keep the last complete snapshot.
            on_refresh_failure(exc)
            if cached.empty:
                return cached
            return cached.loc[cached["begin"].dt.date <= end_day].copy()
        block = response.json()["candles"]
        rows = block["data"]
        if not rows:
            break
        if rows[0] == last_first:
            raise ValueError(f"MOEX returned a repeated candle page at offset {offset}: {url}")
        last_first = rows[0]
        pages.append(pd.DataFrame(rows, columns=block["columns"]))
        if not paginate or len(rows) < 500:
            break
        offset += len(rows)

    if not pages:
        return cached
    incoming = pd.concat(pages, ignore_index=True)
    incoming["begin"] = pd.to_datetime(incoming["begin"])
    result = pd.concat([cached, incoming], ignore_index=True)
    result = (result.drop_duplicates("begin", keep="last").sort_values("begin")
              .loc[lambda frame: frame["begin"].dt.date <= end_day])
    if result.empty:
        return result

    cache_dir.mkdir(parents=True, exist_ok=True)
    # Save only after every page succeeds. Replace atomically to keep the old cache on failure.
    payload = json.loads(result.to_json(orient="split", date_format="iso"))
    record = {"through": end, "columns": payload["columns"], "rows": payload["data"]}
    with NamedTemporaryFile(dir=cache_dir, delete=False) as file:
        pending = Path(file.name)
    try:
        with gzip.open(pending, "wt", encoding="utf-8") as compressed:
            json.dump(record, compressed, separators=(",", ":"))
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return result
