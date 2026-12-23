"""
Real, public ER data
====================

Downloads and parses the two public datasets behind ``reports/real_data_results.md``:

* **NHAMCS** (CDC): a national sample of US emergency visits. The public files give the
  month, weekday and arrival time of a visit but not its date, so they can test the
  urgency model and not a daily forecast.
* **Iowa ED arrivals** (CC0): every arrival at one Iowa hospital, by hour, 2014-2017.
  Choudhury A, Urena E. "Forecasting hourly emergency department arrival using time
  series analysis". https://doi.org/10.5061/dryad.q57d4g4

Files are cached in ``data/raw/real`` (git-ignored) and checked against known SHA-256
sums, so a changed upstream file stops the run instead of quietly changing the results.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data/raw/real")
MIN_DAILY_ARRIVALS = 10  # fewer than this is a gap in the export, not a quiet day

_NHAMCS_BASE = (
    "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/dataset_documentation/nhamcs/stata/"
)
_IOWA_URL = (
    "https://zenodo.org/api/records/5021567/files/Supplementary%20file%201.xlsx/content"
)

# name -> (URL, SHA-256 of the file as downloaded for the published results)
SOURCES: Dict[str, Tuple[str, str]] = {
    "nhamcs_2018.zip": (
        _NHAMCS_BASE + "ED2018-stata.zip",
        "78cbde244c3ec6e1f9d41853b027df12a40ccac75a7fdb5ed3c45a865750f132",
    ),
    "nhamcs_2019.zip": (
        _NHAMCS_BASE + "ED2019-stata.zip",
        "1c62f4f240390b9f73bf32bce2b65ec662e98db13d81bfe5aaa5192a148aae9f",
    ),
    "nhamcs_2020.zip": (
        _NHAMCS_BASE + "ed2020-stata.zip",
        "1c9de2ddd3e3ada0fa1b9faafeac6471f5f27b4e614908636d4eaff511d93a1b",
    ),
    "nhamcs_2021.zip": (
        _NHAMCS_BASE + "ed2021-stata.zip",
        "d1e33d8189077b6ad3271068f9765dd96c3affbfe628f2079611326968623e47",
    ),
    "nhamcs_2022.zip": (
        _NHAMCS_BASE + "ed2022-stata.zip",
        "aa32e635ef9564b1c8e03cea16c87ec2ed02e9a928d22a257df18100a38ad683",
    ),
    "iowa_ed_arrivals.xlsx": (
        _IOWA_URL,
        "6e9f8a4386fd05103e6f95add37ec62df3a7709efb3335d466b06ce75ad5e34f",
    ),
}

# Known when the patient reaches triage. Diagnoses, tests, waiting time and the outcome
# of the visit come later and are left out on purpose.
NHAMCS_COLUMNS = [
    "VMONTH",
    "VDAYR",
    "ARRTIME",
    "AGE",
    "SEX",
    "PAYTYPER",
    "ARREMS",
    "TEMPF",
    "PULSE",
    "RESPR",
    "BPSYS",
    "BPDIAS",
    "POPCT",
    "PAINSCALE",
    "RFV1",
    "IMMEDR",
    "HOSPCODE",
    "PATWT",
]


def fetch(name: str, cache_dir: Path = CACHE_DIR) -> Path:
    """Return the cached path of a source file, downloading it if needed."""
    url, expected = SOURCES[name]
    path = Path(cache_dir) / name
    if not path.exists():
        logger.info("Downloading %s", url)
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            content = response.read()
        path.write_bytes(content)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(
            f"{path} has SHA-256 {actual}, expected {expected}. The upstream file has "
            "changed or the download is incomplete: delete it and try again."
        )
    return path


def load_nhamcs(years: Iterable[int], cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Load the public-use emergency files, one row per sampled visit."""
    frames = []
    for year in years:
        with zipfile.ZipFile(fetch(f"nhamcs_{year}.zip", cache_dir)) as archive:
            member = next(n for n in archive.namelist() if n.lower().endswith(".dta"))
            raw = pd.read_stata(
                io.BytesIO(archive.read(member)), convert_categoricals=False
            )
        raw.columns = [c.upper() for c in raw.columns]
        frames.append(raw[NHAMCS_COLUMNS].assign(YEAR=year))
    return pd.concat(frames, ignore_index=True)


def clean_nhamcs(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Turn survey codes into features and a label.

    Keeps visits with a recorded triage level (``IMMEDR`` 1-5). Visits that are blank,
    unknown, or from departments without nurse triage have no label and are dropped.
    ``high_acuity`` is 1 for immediate or emergent (levels 1-2), as in the pipeline.
    """
    df = raw.apply(pd.to_numeric, errors="coerce")
    df = df[df["IMMEDR"].between(1, 5)].reset_index(drop=True)

    out = pd.DataFrame(index=df.index)
    out["AGE"] = df["AGE"]
    out["SEX"] = df["SEX"]
    out["month"] = df["VMONTH"]
    out["day_of_week"] = (df["VDAYR"] - 2) % 7  # CDC: 1 = Sunday. Here: 0 = Monday.
    out["arrival_hour"] = (df["ARRTIME"].where(df["ARRTIME"] >= 0)) // 100
    payer = df["PAYTYPER"]
    # 5 = self-pay, 6 = no charge or charity. Negative codes are blank or unknown.
    out["has_insurance"] = (~payer.isin([5, 6])).astype(float).where(payer > 0)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_monday"] = (out["day_of_week"] == 0).astype(int)
    out["is_flu_season"] = out["month"].isin([10, 11, 12, 1, 2, 3]).astype(int)
    out["weekend_evening"] = (
        (out["is_weekend"] == 1) & (out["arrival_hour"] >= 18)
    ).astype(int)
    for column, period in (("day_of_week", 7), ("month", 12)):
        angle = 2 * np.pi * out[column] / period
        out[f"{column}_sin"], out[f"{column}_cos"] = np.sin(angle), np.cos(angle)

    out["by_ambulance"] = df["ARREMS"].map({1: 1.0, 2: 0.0})
    # Negative codes are blank or unknown; 998 means taken by palpation or Doppler; a
    # recorded 0 is kept only where it is a real answer (pain).
    limits = {
        "TEMPF": (800, 1100),
        "PULSE": (1, 300),
        "RESPR": (1, 150),
        "BPSYS": (1, 300),
        "BPDIAS": (1, 200),
        "POPCT": (1, 100),
        "PAINSCALE": (0, 10),
    }
    for column, (low, high) in limits.items():
        out[column] = df[column].where(df[column].between(low, high))
    # Reason for visit: the survey's 4-digit code, without the subcategory digit.
    # 0 = not recorded.
    out["reason"] = (df["RFV1"].clip(lower=0).fillna(0) // 10).astype(int)

    out["high_acuity"] = df["IMMEDR"].isin([1, 2]).astype(int)
    out["triage_level"] = df["IMMEDR"].astype(int)
    # Hospital codes restart each year, so a code only means something with its year.
    out["hospital"] = df["YEAR"].astype(int) * 10_000 + df["HOSPCODE"].astype(int)
    out["weight"] = df["PATWT"]
    out["YEAR"] = df["YEAR"].astype(int)
    return out


def parse_iowa_arrivals(sheet: pd.DataFrame) -> pd.Series:
    """
    Turn the published pivot table (hour within year, by calendar day) into an hourly
    series.

    48 days are missing from the source, nearly all of them the last day of a month: 44
    are empty and 4 hold a single stray arrival, against 54 on the quietest real day. They
    are left out here, because they are gaps and not days without patients.
    """
    labels = sheet[0].map(str)
    header = next(i for i, label in enumerate(labels) if label == "Row Labels") - 1
    days = [
        (column, text)
        for column, text in sheet.iloc[header].items()
        if isinstance(text, str) and re.fullmatch(r"\d{1,2}-[A-Z][a-z]{2}", text)
    ]
    values: Dict[pd.Timestamp, int] = {}
    for row, label in enumerate(labels):
        if not re.fullmatch(r"20\d\d", label):
            continue
        for column, text in days:
            hours = pd.to_numeric(sheet.iloc[row + 1 : row + 25][column]).fillna(0)
            total = sheet.at[row, column]
            if hours.sum() > 0 and total != hours.sum():
                raise ValueError(f"{text}-{label}: hours add up to {hours.sum()}")
            if hours.sum() < MIN_DAILY_ARRIVALS:
                continue
            midnight = pd.to_datetime(f"{text}-{label}", format="%d-%b-%Y")
            for hour, count in enumerate(hours):
                values[midnight + pd.Timedelta(hours=hour)] = int(count)
    return pd.Series(values, name="arrivals").sort_index()


def load_iowa_arrivals(cache_dir: Path = CACHE_DIR) -> pd.Series:
    """Load the hourly arrivals of one Iowa hospital, 2014-2017."""
    path = fetch("iowa_ed_arrivals.xlsx", cache_dir)
    return parse_iowa_arrivals(pd.read_excel(path, header=None))
