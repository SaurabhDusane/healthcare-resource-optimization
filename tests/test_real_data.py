"""Tests for the real-data loader and evaluation. No network: tiny made-up inputs."""

import numpy as np
import pandas as pd
import pytest

from src.data import real_data
from src.data.real_data import NHAMCS_COLUMNS, clean_nhamcs, parse_iowa_arrivals
from src.evaluation.real_data import backtest_year, fill_gaps, reason_columns


def nhamcs_row(**changes):
    row = dict.fromkeys(NHAMCS_COLUMNS, 1)
    row.update(VDAYR=2, ARRTIME="1830", AGE=40, IMMEDR=3, TEMPF=986, PULSE=80)
    row.update(BPDIAS=70, POPCT=98, RFV1=14150, HOSPCODE=7, PATWT=10.0, YEAR=2022)
    return {**row, **changes}


def test_only_visits_with_a_triage_level_are_kept():
    codes = [-9, -8, 0, 1, 2, 3, 4, 5, 7]
    df = clean_nhamcs(pd.DataFrame([nhamcs_row(IMMEDR=c) for c in codes]))
    assert df["triage_level"].tolist() == [1, 2, 3, 4, 5]
    assert df["high_acuity"].tolist() == [1, 1, 0, 0, 0]


def test_survey_codes_become_missing_values():
    row = nhamcs_row(PULSE=998, BPDIAS=998, POPCT=-9, PAINSCALE=-8, ARREMS=-9)
    df = clean_nhamcs(pd.DataFrame([{**row, "PAYTYPER": -8, "RFV1": -9}]))
    columns = ["PULSE", "BPDIAS", "POPCT", "PAINSCALE", "by_ambulance", "has_insurance"]
    assert df[columns].isna().all(axis=None)
    assert df["reason"].item() == 0


def test_weekday_hour_and_insurance_are_decoded():
    df = clean_nhamcs(
        pd.DataFrame([nhamcs_row(VDAYR=1, PAYTYPER=5), nhamcs_row(VDAYR=2, PAYTYPER=3)])
    )
    assert df["day_of_week"].tolist() == [6, 0]  # Sunday, Monday
    assert df["arrival_hour"].tolist() == [18, 18]
    assert df["has_insurance"].tolist() == [0, 1]
    assert df["reason"].tolist() == [1415, 1415]


def test_no_input_reveals_the_label():
    low, high = (
        clean_nhamcs(pd.DataFrame([nhamcs_row(IMMEDR=level)])) for level in (5, 1)
    )
    inputs = low.columns.difference(["high_acuity", "triage_level"])
    pd.testing.assert_frame_equal(low[inputs], high[inputs])


def pivot(days, total_error=0):
    """A sheet laid out like the published one, for 2014 only."""
    sheet = [["Sum of Count", "Column Labels"] + [None] * (len(days) - 1)]
    sheet.append([None] + [name for name, _ in days])
    sheet.append(["Row Labels"] + ["Jan"] * len(days))
    sheet.append(["2014"] + [sum(h) + total_error if h else None for _, h in days])
    for hour in range(24):
        sheet.append([f"hour {hour}"] + [h[hour] if h else None for _, h in days])
    return pd.DataFrame(sheet)


def test_days_missing_from_the_export_are_gaps_not_zeros():
    full, stray = [4] * 24, [1] + [0] * 23
    days = [("30-Jan", full), ("31-Jan", None), ("1-Feb", stray), ("2-Feb", full)]
    hourly = parse_iowa_arrivals(pivot(days))
    daily = hourly.resample("D").sum(min_count=1)
    assert daily.isna().tolist() == [False, True, True, False]
    assert daily["2014-01-30"] == 96


def test_a_day_whose_hours_do_not_add_up_is_refused():
    with pytest.raises(ValueError, match="add up"):
        parse_iowa_arrivals(pivot([("1-Jan", [4] * 24)], total_error=1))


def test_a_changed_download_is_refused(tmp_path):
    (tmp_path / "iowa_ed_arrivals.xlsx").write_bytes(b"something else")
    with pytest.raises(ValueError, match="SHA-256"):
        real_data.fetch("iowa_ed_arrivals.xlsx", tmp_path)


def test_gaps_are_filled_with_the_same_weekday():
    daily = pd.Series(
        np.arange(21.0), index=pd.date_range("2014-01-01", periods=21, freq="D")
    )
    daily.iloc[10] = np.nan
    assert fill_gaps(daily).iloc[10] == 3.0


def test_reasons_are_chosen_from_the_training_years():
    train = pd.DataFrame({"reason": [1415] * 100 + [1050] * 99 + [0] * 500})
    later = pd.DataFrame({"reason": [1050] * 500 + [1415]})
    assert reason_columns(train, later).columns.tolist() == ["reason_1415"]


def test_forecasts_never_see_the_future(monkeypatch):
    index = pd.date_range("2015-01-01", "2016-12-31", freq="D")
    daily = pd.Series(100.0, index=index)
    daily.iloc[-10] = np.nan
    seen = []

    def spy(train, horizon):
        seen.append(train.index[-1])
        return np.full(horizon, 100.0)

    monkeypatch.setattr("src.evaluation.real_data.FORECASTERS", {"spy": spy})
    report = backtest_year(daily, 2016)
    starts = pd.date_range("2016-01-01", periods=26, freq="14D")
    assert seen == list(starts - pd.Timedelta(days=1))
    assert report["spy"]["mae"] == 0
    assert report["_days_scored"] == 26 * 14 - 1
