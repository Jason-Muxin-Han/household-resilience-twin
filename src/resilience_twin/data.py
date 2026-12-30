"""World Bank public data acquisition, provenance hashing and offline reproducibility."""
from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import DATA_DIR

INDICATORS: dict[str, str] = {
    "FP.CPI.TOTL.ZG": "Inflation, consumer prices (annual %)",
    "NY.GDP.PCAP.KD.ZG": "GDP per capita growth (annual %)",
    "SL.UEM.TOTL.ZS": "Unemployment, total (% of total labor force, modeled ILO estimate)",
    "FR.INR.LEND": "Lending interest rate (%)",
    "SP.DYN.LE00.IN": "Life expectancy at birth, total (years)",
    "SP.DYN.LE00.MA.IN": "Life expectancy at birth, male (years)",
    "SP.DYN.LE00.FE.IN": "Life expectancy at birth, female (years)",
    "SP.DYN.AMRT.MA": "Probability of dying among males ages 15-60 (per 1,000)",
    "SP.DYN.AMRT.FE": "Probability of dying among females ages 15-60 (per 1,000)",
    "SH.XPD.OOPC.CH.ZS": "Out-of-pocket expenditure (% of current health expenditure)",
    "SH.XPD.CHEX.PC.CD": "Current health expenditure per capita (current US$)",
    "NY.GDP.PCAP.CD": "GDP per capita (current US$)",
    "PA.NUS.FCRF": "Official exchange rate (LCU per US$, period average)",
    "EN.ATM.PM25.MC.M3": "PM2.5 air pollution, mean annual exposure (micrograms per cubic meter)",
    "SP.POP.65UP.TO.ZS": "Population ages 65 and above (% of total population)",
}

COUNTRIES = ("CHN", "USA", "JPN", "KOR", "DEU", "GBR", "IND")


def _fetch_indicator(country: str, code: str, start: int = 1990, end: int = 2025, retries: int = 3) -> dict[str, Any]:
    url = (
        f"https://api.worldbank.org/v2/country/{country}/indicator/{code}"
        f"?format=json&date={start}:{end}&per_page=200"
    )
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Household-Resilience-Twin/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if not isinstance(payload, list) or len(payload) < 2:
                raise ValueError(f"Unexpected World Bank payload for {country}/{code}: {str(payload)[:120]}")
            records = payload[1] or []
            rows = [
                {
                    "country": country,
                    "indicator": code,
                    "indicator_name": r.get("indicator", {}).get("value", INDICATORS.get(code, code)),
                    "year": int(r["date"]),
                    "value": float(r["value"]) if r["value"] is not None else None,
                    "obs_status": r.get("obs_status", ""),
                }
                for r in records
            ]
            return {"url": url, "rows": rows, "lastupdated": (payload[0] or {}).get("lastupdated")}
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            last_exc = exc
    raise RuntimeError(f"Failed to fetch {url}: {last_exc}")


def download_world_bank(
    countries: tuple[str, ...] = COUNTRIES,
    indicators: dict[str, str] | None = None,
    raw_path: Path | None = None,
    processed_dir: Path | None = None,
    start: int = 1990,
    end: int = 2025,
) -> dict[str, Any]:
    """Download public data and persist raw JSON plus SHA-256 provenance manifest."""
    raw_path = raw_path or DATA_DIR / "raw" / "worldbank_snapshot.json"
    processed_dir = processed_dir or DATA_DIR / "processed"
    indicators = indicators or INDICATORS
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    lastupdated_values: set[str] = set()
    from concurrent.futures import ThreadPoolExecutor, as_completed

    tasks = [(country, code) for country in countries for code in indicators]
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(_fetch_indicator, c, code, start, end): (c, code) for c, code in tasks}
        for fut in as_completed(futures):
            country, code = futures[fut]
            try:
                res = fut.result()
                all_rows.extend(res["rows"])
                sources.append({"country": country, "indicator": code, "url": res["url"], "status": "ok"})
                if res.get("lastupdated"):
                    lastupdated_values.add(res["lastupdated"])
            except RuntimeError as exc:
                failures.append({"country": country, "indicator": code, "error": str(exc)[:300]})
    # Deterministic ordering independent of network completion order.
    all_rows.sort(key=lambda r: (r["country"], r["indicator"], r["year"]))
    sources.sort(key=lambda s: (s["country"], s["indicator"]))

    retrieved_at = datetime.now(timezone.utc).isoformat()
    bundle = {
        "provenance": {
            "source": "World Bank Indicators API v2",
            "retrieved_at_utc": retrieved_at,
            "world_bank_lastupdated": sorted(lastupdated_values),
            "start_year": start,
            "end_year": end,
            "countries": list(countries),
            "indicators": indicators,
            "failures": failures,
        },
        "sources": sources,
        "rows": all_rows,
    }
    canonical = json.dumps(bundle, ensure_ascii=False, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    bundle["provenance"]["payload_sha256_excluding_manifest"] = digest
    raw_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")

    df = pd.DataFrame(all_rows)
    df.to_csv(processed_dir / "indicators_long.csv", index=False)
    chn = df[(df["country"] == "CHN") & df["value"].notna()].pivot_table(
        index="year", columns="indicator", values="value", aggfunc="first"
    ).sort_index()
    chn.to_csv(processed_dir / "china_macro.csv")
    manifest = {
        "file": str(raw_path.relative_to(PROJECT_ROOT_SAFE(raw_path))),
        "sha256_file": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "rows": len(all_rows),
        "sources_ok": len(sources),
        "failures": failures,
        "retrieved_at_utc": retrieved_at,
    }
    (raw_path.parent / "provenance_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return bundle


FRED_MONTHLY_SERIES = {
    "CPALTT01CNM659N": "China CPI all items, growth rate same period previous year (%, monthly)",
    "INTDSRCNM193N": "China short-term interest rate series INTDSRCNM193N (percent per annum, monthly, OECD MEI via FRED)",
    "EXCHUS": "Chinese Yuan Renminbi to U.S. Dollar spot exchange rate (CNY per USD, monthly, Federal Reserve Board via FRED)",
}


def download_fred_monthly(
    series: dict[str, str] | None = None,
    raw_path: Path | None = None,
    processed_dir: Path | None = None,
) -> dict[str, Any]:
    """Download FRED CSV series without an API key and cache exact raw observations."""
    import csv
    import io

    series = series or FRED_MONTHLY_SERIES
    raw_path = raw_path or DATA_DIR / "raw" / "fred_monthly_snapshot.json"
    processed_dir = processed_dir or DATA_DIR / "processed"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    bundle_rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for sid, label in series.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        import subprocess

        last_exc: Exception | None = None
        text = ""
        for _ in range(3):
            try:
                proc = subprocess.run(
                    ["curl", "-L", "--fail", "--connect-timeout", "10", "--max-time", "35", "-sS", url],
                    capture_output=True,
                    text=True,
                    timeout=45,
                    check=False,
                )
                text = proc.stdout
                if proc.returncode == 0 and text.startswith("observation_date"):
                    break
                raise ValueError(f"FRED curl rc={proc.returncode}, non-CSV response: {proc.stderr[:120]}")
            except Exception as exc:
                last_exc = exc
        else:
            raise RuntimeError(f"Unable to download FRED {sid}: {last_exc}")
        reader = list(csv.reader(io.StringIO(text)))[1:]
        for r in reader:
            if len(r) >= 2 and r[1] not in ("", "."):
                bundle_rows.append({"series_id": sid, "date": r[0], "value": float(r[1])})
        sources.append({"series_id": sid, "label": label, "url": url})
    bundle = {
        "provenance": {
            "source": "Federal Reserve Economic Data (FRED) public CSV endpoint",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "series": series,
            "sources": sources,
        },
        "rows": bundle_rows,
    }
    raw_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    df = pd.DataFrame(bundle_rows)
    wide = df.pivot(index="date", columns="series_id", values="value").sort_index()
    wide.to_csv(processed_dir / "fred_monthly_wide.csv")
    (raw_path.parent / "fred_provenance_manifest.json").write_text(
        json.dumps(
            {
                "sha256_file": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                "rows": len(bundle_rows),
                "retrieved_at_utc": bundle["provenance"]["retrieved_at_utc"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return bundle


def load_fred_monthly(allow_download: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load aligned monthly macro series used by the HMM, with offline fallback."""
    raw_path = DATA_DIR / "raw" / "fred_monthly_snapshot.json"
    if allow_download or not raw_path.exists():
        try:
            bundle = download_fred_monthly(raw_path=raw_path)
        except Exception:
            if not raw_path.exists():
                raise
            bundle = json.loads(raw_path.read_text(encoding="utf-8"))
    else:
        bundle = json.loads(raw_path.read_text(encoding="utf-8"))
    df = pd.DataFrame(bundle["rows"])
    wide = df.pivot(index="date", columns="series_id", values="value").sort_index()
    wide.index = pd.to_datetime(wide.index)
    # YoY depreciation of CNY per USD: positive = depreciation / external currency pressure.
    fx = wide["EXCHUS"]
    fx_yoy = fx / fx.shift(12) - 1.0
    short_rate = wide["INTDSRCNM193N"] / 100.0
    aligned = pd.DataFrame(
        {
            "inflation": wide["CPALTT01CNM659N"] / 100.0,
            "short_rate": short_rate,
            # Cyclical interest-rate impulse relative to 5-year rolling trend removes secular nominal-rate downtrend.
            "rate_gap": short_rate - short_rate.rolling(60, min_periods=24).mean(),
            "fx_dep_yoy": fx_yoy,
        }
    ).dropna()
    return aligned, bundle["provenance"]


def PROJECT_ROOT_SAFE(path: Path) -> Path:
    from .config import PROJECT_ROOT

    try:
        return PROJECT_ROOT
    except Exception:
        return path.parent


def load_world_bank(
    raw_path: Path | None = None,
    allow_download: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load bundled raw snapshot; optionally refresh from API first."""
    raw_path = raw_path or DATA_DIR / "raw" / "worldbank_snapshot.json"
    if allow_download or not raw_path.exists():
        try:
            bundle = download_world_bank(raw_path=raw_path)
        except Exception:
            if not raw_path.exists():
                raise
            bundle = json.loads(raw_path.read_text(encoding="utf-8"))
    else:
        bundle = json.loads(raw_path.read_text(encoding="utf-8"))
    rows = [r for r in bundle["rows"] if r.get("value") is not None]
    return pd.DataFrame(rows), bundle["provenance"]


def series_table(df: pd.DataFrame, country: str = "CHN") -> pd.DataFrame:
    sub = df[df["country"] == country]
    return sub.pivot_table(index="year", columns="indicator", values="value", aggfunc="first").sort_index()


def latest_value(table: pd.DataFrame, code: str, fallback: float) -> float:
    if code not in table.columns:
        return float(fallback)
    s = table[code].dropna()
    return float(s.iloc[-1]) if len(s) else float(fallback)


def pooled_macro_panel(df: pd.DataFrame, codes: tuple[str, ...] = ("FP.CPI.TOTL.ZG", "NY.GDP.PCAP.KD.ZG", "SL.UEM.TOTL.ZS")) -> np.ndarray:
    """Stack country-year adverse macro feature vectors (decimal units) for tail calibration."""
    vectors: list[list[float]] = []
    for country, sub in df.groupby("country"):
        tab = sub.pivot_table(index="year", columns="indicator", values="value", aggfunc="first").sort_index()
        if not all(c in tab.columns for c in codes):
            continue
        x = tab[list(codes)].dropna().to_numpy(dtype=float)
        # Convert percent units to decimal rates; ordering [inflation, growth, unemployment].
        vectors.extend((x / 100.0).tolist())
    return np.asarray(vectors, dtype=float)
