# Results on real data

Written by `python -m src.evaluation.real_data` on 2026-12-23. The numbers come
from `real_data_results.json`; nothing here is typed by hand.

## 1. Which visits are urgent?

**Data:** the CDC's national survey of emergency visits (NHAMCS). Trained on
47,917 visits from 2018 to 2021,
tested on 10,207 visits to 147 hospitals in
2022. 17% of the test visits were urgent
(triage level 1 or 2).

| Inputs | ROC-AUC on 2022 (95% interval) |
| --- | --- |
| Arrived by ambulance or not, no model | 0.60 |
| Arrival details only (the pipeline's 14 inputs) | 0.62 (0.60 to 0.64) |
| **Plus reason for visit, vital signs, pain and ambulance** | **0.80 (0.78 to 0.81)** |

ROC-AUC is the chance that the model ranks an urgent visit above a non-urgent one: 0.50 is
guessing and 1.00 is perfect. If the model flags the top 20% of visits,
it catches 53% of the urgent ones, and
45% of its flags are right.

## 2. How many patients will arrive?

**Data:** 142,001 arrivals at one Iowa hospital, 2014 to 2017 (public domain,
[Choudhury and Urena](https://doi.org/10.5061/dryad.q57d4g4)). Each forecast covers the next
14 days using only the past. The model was chosen on
2016 and tested on 2017, when the hospital averaged
115 arrivals a day.

| Forecast | 2016: off by, a day | 2017: off by, a day | 2017, percent |
| --- | --- | --- | --- |
| Calendar model (weekday, season, trend, holidays) **(chosen)** | 9.1 | 9.5 | 8.6% |
| Average of the same weekday, last 8 weeks | 9.7 | 10.1 | 9.1% |
| ARIMA(5,1,1), the pipeline's default | 9.8 | 10.2 | 9.2% |
| Small neural network | 11.9 | 10.7 | 9.5% |
| Last week repeated | 11.8 | 12.9 | 11.6% |

Random day-to-day variation alone (a Poisson process with a known average) would put even a
perfect forecast off by about 8.6 arrivals a day.

## 3. Does the survey back up the project's assumptions?

- **Uninsured patients and non-urgent visits:** 40% of uninsured visits
  were non-urgent, against 32% of insured ones. That is an odds ratio of
  1.4 (95% interval 1.2 to 1.6), estimated for the US
  with survey weights.
- **Busiest time:** at the Iowa hospital it was Mon 12:00. Monday was
  the busiest day (107 arrivals on average).

## Limits

- The label is a nurse's triage level, so the urgency model learns to agree with nurses. It
  isn't evidence that anyone was treated better, and it isn't a medical device.
- About a third of the survey's visits have no triage level and are left out.
- The survey gives no visit dates, so it can't be used for a daily forecast.
- The demand results are for one hospital. 48 days, nearly all month-ends,
  are missing from its data; they are filled in for training and never scored.
- Social media and news signals aren't tested here: no matching real data was available.
