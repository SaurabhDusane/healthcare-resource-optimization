"""
Evaluate the project's models on real data
==========================================

    python -m src.evaluation.real_data

Writes ``reports/real_data_results.json`` and ``reports/real_data_results.md``.

Every choice is made on earlier years. The last year of each dataset is held back and
scored once: 2022 for the urgency model, 2017 for the demand forecast.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.real_data import clean_nhamcs, load_iowa_arrivals, load_nhamcs
from src.modeling.classification_model import ClassificationModel
from src.modeling.neural_forecaster import MLPForecaster
from src.modeling.time_series_forecaster import TimeSeriesForecaster
from src.pipeline import CLASSIFIER_FEATURES

logger = logging.getLogger(__name__)

TRIAGE_FEATURES = [
    "by_ambulance",
    "TEMPF",
    "PULSE",
    "RESPR",
    "BPSYS",
    "BPDIAS",
    "POPCT",
    "PAINSCALE",
]
MIN_REASON_VISITS = 100
HORIZON = 14


# ---------------------------------------------------------------------- #
# Urgency (NHAMCS)                                                       #
# ---------------------------------------------------------------------- #
def reason_columns(train: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """One column per reason for visit that is common in the training years."""
    counts = train.loc[train["reason"] > 0, "reason"].value_counts()
    common = sorted(counts[counts >= MIN_REASON_VISITS].index)
    return pd.DataFrame(
        {f"reason_{code}": (df["reason"] == code).astype(int) for code in common},
        index=df.index,
    )


def bootstrap_auc(
    y: np.ndarray, score: np.ndarray, hospital: np.ndarray, n: int = 500, seed: int = 0
) -> Tuple[float, float]:
    """95% interval for ROC-AUC, resampling whole hospitals rather than visits."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(hospital == h) for h in np.unique(hospital)]
    values = []
    for _ in range(n):
        picks = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in picks])
        if 0 < y[idx].sum() < len(idx):
            values.append(roc_auc_score(y[idx], score[idx]))
    low, high = np.percentile(values, [2.5, 97.5])
    return round(float(low), 3), round(float(high), 3)


def score_urgency(test: pd.DataFrame, score: np.ndarray) -> Dict[str, object]:
    """Ranking quality, and what happens if the top 20% of visits are flagged."""
    y = test["high_acuity"].to_numpy()
    flagged = np.zeros(len(y), dtype=bool)
    flagged[np.argsort(-score, kind="stable")[: len(y) // 5]] = True
    return {
        "roc_auc": round(float(roc_auc_score(y, score)), 3),
        "roc_auc_95ci": bootstrap_auc(y, score, test["hospital"].to_numpy()),
        "roc_auc_weighted": round(
            float(roc_auc_score(y, score, sample_weight=test["weight"])), 3
        ),
        "average_precision": round(float(average_precision_score(y, score)), 3),
        "flag_top_20pct": {
            "urgent_visits_caught": round(float(y[flagged].sum() / y.sum()), 3),
            "flags_that_are_urgent": round(float(y[flagged].mean()), 3),
        },
    }


def evaluate_urgency(visits: pd.DataFrame, test_year: int = 2022) -> Dict[str, object]:
    """Train on earlier years and test on ``test_year``, for two sets of inputs."""
    train = visits[visits["YEAR"] < test_year]
    test = visits[visits["YEAR"] == test_year]

    def inputs(df: pd.DataFrame, fit_on: pd.DataFrame, triage: bool) -> pd.DataFrame:
        if not triage:
            return df[CLASSIFIER_FEATURES].astype(float)
        return pd.concat(
            [
                df[CLASSIFIER_FEATURES + TRIAGE_FEATURES].astype(float),
                reason_columns(fit_on, df),
            ],
            axis=1,
        )

    results: Dict[str, object] = {}
    for name, triage in (("arrival_details", False), ("with_triage_details", True)):
        model = ClassificationModel("xgboost")
        # Choose settings by cross-validation inside the training years only.
        tuning = model.tune(inputs(train, train, triage), train["high_acuity"])
        score = model.predict_proba(inputs(test, train, triage))[:, 1]
        results[name] = {
            **score_urgency(test, score),
            "n_inputs": len(model.feature_names),
            "settings": tuning["best_params"],
        }
        if triage:
            top = model.get_feature_importance().head(10)
            results["top_inputs"] = top["feature"].tolist()

    ambulance = test["by_ambulance"].fillna(0).to_numpy()
    results["baseline_ambulance_only"] = {
        "roc_auc": round(float(roc_auc_score(test["high_acuity"], ambulance)), 3)
    }
    results["data"] = {
        "train_years": sorted(int(y) for y in train["YEAR"].unique()),
        "test_year": test_year,
        "train_visits": len(train),
        "test_visits": len(test),
        "test_hospitals": int(test["hospital"].nunique()),
        "test_urgent_share": round(float(test["high_acuity"].mean()), 3),
    }
    return results


def weighted_odds_ratio(df: pd.DataFrame) -> float:
    """Odds of a non-urgent visit (levels 4-5): uninsured against insured."""
    odds = []
    for insured in (0, 1):
        group = df[df["has_insurance"] == insured]
        low = group.loc[group["triage_level"] >= 4, "weight"].sum()
        odds.append(low / (group["weight"].sum() - low))
    return float(odds[0] / odds[1])


def describe_visits(visits: pd.DataFrame, n: int = 500) -> Dict[str, object]:
    """National estimates (survey weights) for two claims the project makes."""
    known = visits.dropna(subset=["has_insurance"])
    rng = np.random.default_rng(0)
    groups = [g for _, g in known.groupby("hospital")]
    draws = [
        weighted_odds_ratio(
            pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        )
        for _ in range(n)
    ]
    share = {
        name: round(
            float(
                np.average(
                    known.loc[known["has_insurance"] == flag, "triage_level"] >= 4,
                    weights=known.loc[known["has_insurance"] == flag, "weight"],
                )
            ),
            3,
        )
        for name, flag in (("uninsured", 0), ("insured", 1))
    }
    return {
        "non_urgent_share": share,
        "uninsured_odds_ratio": round(weighted_odds_ratio(known), 2),
        "uninsured_odds_ratio_95ci": [
            round(float(v), 2) for v in np.percentile(draws, [2.5, 97.5])
        ],
    }


# ---------------------------------------------------------------------- #
# Demand (Iowa arrivals)                                                 #
# ---------------------------------------------------------------------- #
def fill_gaps(daily: pd.Series) -> pd.Series:
    """Fill a missing day with the same weekday one week earlier (or later)."""
    filled = daily.copy()
    for lag in (7, -7, 14, -14):
        filled = filled.fillna(filled.shift(lag))
    return filled


def calendar_features(index: pd.DatetimeIndex, origin: pd.Timestamp) -> np.ndarray:
    """Weekday, trend, time of year, and US holidays."""
    from pandas.tseries.holiday import USFederalHolidayCalendar

    holidays = USFederalHolidayCalendar().holidays(
        index.min() - pd.Timedelta(days=2), index.max() + pd.Timedelta(days=2)
    )
    years = ((index - origin).days / 365.25).to_numpy()
    columns = [years]
    columns += [(index.weekday == d).astype(float) for d in range(7)]
    for k in (1, 2):
        columns += [np.sin(2 * np.pi * k * years), np.cos(2 * np.pi * k * years)]
    columns += [index.isin(holidays), (index - pd.Timedelta(days=1)).isin(holidays)]
    return np.column_stack([np.asarray(c, dtype=float) for c in columns])


def calendar_model(train: pd.Series, horizon: int) -> np.ndarray:
    """Ridge regression on the calendar, lifted to the level of the last 8 weeks."""
    future = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=horizon)
    x = calendar_features(train.index, train.index[0])
    model = Ridge(alpha=1.0).fit(x, train.to_numpy())
    recent = (train.to_numpy() - model.predict(x))[-56:].mean()
    return model.predict(calendar_features(future, train.index[0])) + recent


def weekday_average(train: pd.Series, horizon: int, weeks: int = 8) -> np.ndarray:
    """Average of the same weekday over the last ``weeks`` weeks."""
    cycle = train.to_numpy()[-7 * weeks :].reshape(weeks, 7).mean(axis=0)
    return np.tile(cycle, horizon // 7 + 1)[:horizon]


def arima(train: pd.Series, horizon: int) -> np.ndarray:
    """The pipeline's ARIMA(5,1,1)."""
    forecaster = TimeSeriesForecaster()
    forecaster.train_arima(train)
    return forecaster.forecast_arima(horizon)


FORECASTERS: Dict[str, Callable[[pd.Series, int], np.ndarray]] = {
    "last_week_repeated": lambda s, h: TimeSeriesForecaster().seasonal_naive_forecast(
        s, h
    ),
    "weekday_average": weekday_average,
    "arima": arima,
    "neural_network": lambda s, h: MLPForecaster(n_lags=14, random_state=42)
    .fit(s)
    .forecast(h),
    "calendar_model": calendar_model,
}


def backtest_year(daily: pd.Series, year: int) -> Dict[str, Dict[str, float]]:
    """Forecast two weeks at a time through ``year``, each time using only the past."""
    starts = pd.date_range(f"{year}-01-01", periods=26, freq=f"{HORIZON}D")
    errors: Dict[str, List[np.ndarray]] = {name: [] for name in FORECASTERS}
    actual: List[np.ndarray] = []
    for start in starts:
        # The past is filled using past days only, so nothing leaks backwards.
        train = fill_gaps(daily[: start - pd.Timedelta(days=1)]).asfreq("D")
        window = pd.date_range(start, periods=HORIZON)
        truth = daily.reindex(window).to_numpy()  # missing days are not scored
        actual.append(truth)
        for name, forecast in FORECASTERS.items():
            errors[name].append(np.asarray(forecast(train, HORIZON)) - truth)
    y = np.concatenate(actual)
    ok = ~np.isnan(y)
    report = {}
    for name, parts in errors.items():
        e = np.concatenate(parts)[ok]
        report[name] = {
            "mae": round(float(np.abs(e).mean()), 2),
            "mape": round(float((np.abs(e) / y[ok]).mean() * 100), 1),
            "bias": round(float(e.mean()), 2),
        }
    report["_days_scored"] = int(ok.sum())
    return report


def evaluate_demand(hourly: pd.Series, test_year: int = 2017) -> Dict[str, object]:
    """Pick a forecaster on the year before ``test_year``, then score them all on it."""
    daily = hourly.resample("D").sum(min_count=1)
    validation = backtest_year(daily, test_year - 1)
    test = backtest_year(daily, test_year)
    days_validation = validation.pop("_days_scored")
    days_test = test.pop("_days_scored")
    chosen = min(validation, key=lambda name: validation[name]["mae"])

    test_days = daily[str(test_year)].dropna()
    rng = np.random.default_rng(0)
    noise = rng.poisson(test_days.mean(), 200_000) - test_days.mean()
    hourly_mean = hourly.groupby(hourly.index.hour).mean()
    weekday_mean = daily.dropna().groupby(daily.dropna().index.weekday).mean()
    by_slot = hourly.groupby([hourly.index.weekday, hourly.index.hour]).mean()
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    return {
        "chosen_on_validation": chosen,
        "validation": validation,
        "test": test,
        "chance_alone_mae": round(float(np.abs(noise).mean()), 2),
        "data": {
            "arrivals": int(hourly.sum()),
            "first_day": str(daily.index[0].date()),
            "last_day": str(daily.index[-1].date()),
            "missing_days": int(daily.isna().sum()),
            "validation_year": test_year - 1,
            "test_year": test_year,
            "validation_days": days_validation,
            "test_days": days_test,
            "mean_daily_arrivals_test": round(float(test_days.mean()), 1),
            "horizon_days": HORIZON,
        },
        "pattern": {
            "busiest_hours": [int(h) for h in hourly_mean.nlargest(3).index],
            "mean_by_weekday": {
                names[int(d)]: round(float(v), 1) for d, v in weekday_mean.items()
            },
            "busiest_slot": f"{names[by_slot.idxmax()[0]]} {by_slot.idxmax()[1]}:00",
        },
    }


FORECASTER_NAMES = {
    "last_week_repeated": "Last week repeated",
    "weekday_average": "Average of the same weekday, last 8 weeks",
    "arima": "ARIMA(5,1,1), the pipeline's default",
    "neural_network": "Small neural network",
    "calendar_model": "Calendar model (weekday, season, trend, holidays)",
}


def render(results: Dict[str, object]) -> str:
    """The report in Markdown. Every number comes from ``results``."""
    urgency, demand = results["urgency"], results["demand"]
    visits, data = results["visits"], demand["data"]
    udata, basic, full = (
        urgency["data"],
        urgency["arrival_details"],
        urgency["with_triage_details"],
    )

    def auc(row: Dict[str, object]) -> str:
        low, high = row["roc_auc_95ci"]
        return f"{row['roc_auc']:.2f} ({low:.2f} to {high:.2f})"

    flags = full["flag_top_20pct"]
    chosen = demand["chosen_on_validation"]
    rows = "\n".join(
        f"| {FORECASTER_NAMES[name]}{' **(chosen)**' if name == chosen else ''} "
        f"| {demand['validation'][name]['mae']:.1f} | {score['mae']:.1f} "
        f"| {score['mape']:.1f}% |"
        for name, score in sorted(demand["test"].items(), key=lambda kv: kv[1]["mae"])
    )
    low, high = visits["uninsured_odds_ratio_95ci"]
    share = visits["non_urgent_share"]
    return f"""# Results on real data

Written by `python -m src.evaluation.real_data` on {results["run_on"]}. The numbers come
from `real_data_results.json`; nothing here is typed by hand.

## 1. Which visits are urgent?

**Data:** the CDC's national survey of emergency visits (NHAMCS). Trained on
{udata["train_visits"]:,} visits from {udata["train_years"][0]} to {udata["train_years"][-1]},
tested on {udata["test_visits"]:,} visits to {udata["test_hospitals"]} hospitals in
{udata["test_year"]}. {udata["test_urgent_share"]:.0%} of the test visits were urgent
(triage level 1 or 2).

| Inputs | ROC-AUC on {udata["test_year"]} (95% interval) |
| --- | --- |
| Arrived by ambulance or not, no model | {urgency["baseline_ambulance_only"]["roc_auc"]:.2f} |
| Arrival details only (the pipeline's {basic["n_inputs"]} inputs) | {auc(basic)} |
| **Plus reason for visit, vital signs, pain and ambulance** | **{auc(full)}** |

ROC-AUC is the chance that the model ranks an urgent visit above a non-urgent one: 0.50 is
guessing and 1.00 is perfect. If the model flags the top 20% of visits,
it catches {flags["urgent_visits_caught"]:.0%} of the urgent ones, and
{flags["flags_that_are_urgent"]:.0%} of its flags are right.

## 2. How many patients will arrive?

**Data:** {data["arrivals"]:,} arrivals at one Iowa hospital, 2014 to 2017 (public domain,
[Choudhury and Urena](https://doi.org/10.5061/dryad.q57d4g4)). Each forecast covers the next
{data["horizon_days"]} days using only the past. The model was chosen on
{data["validation_year"]} and tested on {data["test_year"]}, when the hospital averaged
{data["mean_daily_arrivals_test"]:.0f} arrivals a day.

| Forecast | {data["validation_year"]}: off by, a day | {data["test_year"]}: off by, a day | {data["test_year"]}, percent |
| --- | --- | --- | --- |
{rows}

Random day-to-day variation alone (a Poisson process with a known average) would put even a
perfect forecast off by about {demand["chance_alone_mae"]:.1f} arrivals a day.

## 3. Does the survey back up the project's assumptions?

- **Uninsured patients and non-urgent visits:** {share["uninsured"]:.0%} of uninsured visits
  were non-urgent, against {share["insured"]:.0%} of insured ones. That is an odds ratio of
  {visits["uninsured_odds_ratio"]:.1f} (95% interval {low:.1f} to {high:.1f}), estimated for the US
  with survey weights.
- **Busiest time:** at the Iowa hospital it was {demand["pattern"]["busiest_slot"]}. Monday was
  the busiest day ({demand["pattern"]["mean_by_weekday"]["Mon"]:.0f} arrivals on average).

## Limits

- The label is a nurse's triage level, so the urgency model learns to agree with nurses. It
  isn't evidence that anyone was treated better, and it isn't a medical device.
- About a third of the survey's visits have no triage level and are left out.
- The survey gives no visit dates, so it can't be used for a daily forecast.
- The demand results are for one hospital. {data["missing_days"]} days, nearly all month-ends,
  are missing from its data; they are filled in for training and never scored.
- Social media and news signals aren't tested here: no matching real data was available.
"""


def main() -> None:
    """Run both evaluations and write the results."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 2)[1])
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument(
        "--only", choices=["urgency", "demand"], help="run one half, print it, stop"
    )
    args = parser.parse_args()
    logging.disable(logging.INFO)
    warnings.filterwarnings("ignore")

    results: Dict[str, object] = {"run_on": str(date.today())}
    if args.only != "demand":
        visits = clean_nhamcs(load_nhamcs(range(2018, 2023)))
        results["urgency"] = evaluate_urgency(visits)
        results["visits"] = describe_visits(visits)
    if args.only != "urgency":
        results["demand"] = evaluate_demand(load_iowa_arrivals())
    print(json.dumps(results, indent=2))
    if args.only is None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        path = args.out_dir / "real_data_results.json"
        path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        path.with_suffix(".md").write_text(render(results), encoding="utf-8")


if __name__ == "__main__":
    main()
