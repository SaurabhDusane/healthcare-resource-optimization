# Executive summary

**Healthcare Resource Optimization** · Saurabh Dusane, M.S. Computer Engineering, Arizona State University

An emergency department needs to know two things early: how many people will arrive, and which of them need care first. This project builds a model for each and tests both on real, public data, using only what would have been known at the time.

## What the tests show

| Question | Data | Result |
| --- | --- | --- |
| Which visits are urgent? | 58,124 visits from the CDC's national survey, 2018 to 2022. Tested on 2022. | ROC-AUC **0.80**, against 0.62 with arrival details only and 0.60 for "came by ambulance" |
| How many patients will arrive? | 142,001 arrivals at one Iowa hospital, 2014 to 2017. Tested on 2017. | Off by **9.5 patients a day (8.6%)** over the next 14 days, against 12.9 for repeating last week |

- **Urgency depends on what the patient reports.** Age, time of day and insurance say little. Adding the reason for the visit, vital signs, pain and ambulance arrival makes the difference. Flagging the top 20% of visits catches 53% of the urgent ones, and 45% of the flags are right.
- **A simple calendar model beat ARIMA and the neural network** (10.2 and 10.7 patients a day). Random variation alone puts even a perfect forecast off by about 8.6, so little room is left without new information.
- **Uninsured visits are more often non-urgent:** 40% against 32%, an odds ratio of 1.4 (95% interval 1.2 to 1.6).
- **Mondays are busiest** at the Iowa hospital, around noon.

## What this doesn't show

- No hospital has used this, so there are no savings, waiting-time or patient-outcome results.
- The urgency model learns to agree with a nurse's triage level. It isn't a medical device.
- The demand result comes from one hospital.
- Whether news and social media can warn of a busy day is still untested on real data.

Method, intervals and limits: [real_data_results.md](real_data_results.md). To repeat it: `make real-data`.

*This replaces an earlier version of this summary. Its figures came from a test dataset that is no longer available, so they can't be checked.*
