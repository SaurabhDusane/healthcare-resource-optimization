# Healthcare Resource Optimization Analytics Platform

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![CI](https://github.com/saurabhdusane/healthcare-resource-optimization/actions/workflows/ci.yml/badge.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

> An end-to-end analytics pipeline for emergency room (ER) demand: data generation and cleaning, a visit-urgency classifier, a demand forecast, surge alerts, and an API with a dashboard.

> **The data is synthetic.** `python main.py` generates its own ER visits and web
> signals, so it runs with **no credentials and no network access**. Every figure in
> this README comes from that generated data and says nothing about real hospitals.
> To use a real CSV in the format of NHAMCS (the CDC's ER visit survey), run
> `python main.py --data-csv <path>`.

## Project Overview

The project asks whether outside signals, such as health news and social media posts, can help a hospital see busy ER days coming. The pipeline is built and tested end to end. The question itself is still open: on the synthetic data, adding those signals doesn't improve the forecast reliably (see [Results](#results)).

### Key Features

- **Synthetic data generator** with five scenarios, including a flu surge and an outbreak
- **Demand forecasting**: ARIMA, a small neural network and a simple seasonal baseline, compared on held-out days
- **Acuity classification**: predicts whether a visit is urgent, using XGBoost by default
- **Early-warning alerts** when a forecast rises well above the historical average
- **FastAPI service** with an HTML dashboard, plus CSV exports for Tableau or Power BI
- **Scrapers** for CDC news, Reddit (needs your own API credentials) and Twitter
- **Engineering**: 130 automated tests, CI, drift monitoring and a model registry

## Technologies Used

**Programming & Libraries:**
- Python 3.10+ (pandas, numpy, scipy, scikit-learn)
- Machine Learning (XGBoost, statsmodels ARIMA/SARIMAX, optional Prophet)
- Web Scraping (requests, BeautifulSoup, PRAW, snscrape)
- NLP (TextBlob)
- Visualization (matplotlib, seaborn)

**Tools & Platforms:**
- FastAPI, Docker, GitHub Actions
- Jupyter Notebooks

## Project Structure

```
healthcare-resource-optimization/
├── main.py             # End-to-end pipeline entry point (synthetic data)
├── Makefile            # Common tasks: data, pipeline, test, lint, check
├── data/               # Raw and processed datasets (git-ignored contents)
├── notebooks/          # Jupyter notebooks for analysis
├── src/
│   ├── data/           # Synthetic data generator
│   ├── scrapers/       # CDC / Reddit / Twitter scrapers
│   ├── data_processing/# Cleaning, feature engineering, dashboard export
│   ├── modeling/       # Forecasting + classification models
│   ├── analysis/       # Statistics, EDA, sentiment
│   ├── alerts/         # Early-warning system + notifiers
│   ├── api/            # FastAPI service + HTML dashboard
│   ├── monitoring/     # Data-drift monitoring (PSI + KS)
│   ├── orchestration/  # Flow runner (+ optional Prefect adapter)
│   ├── pipeline.py     # Pipeline orchestration
│   └── utils/          # Logging, experiment tracking, helpers
├── Dockerfile          # API container image
├── docker-compose.yml  # One-command API deployment
├── tests/              # Pytest suite
├── models/             # Trained ML models (git-ignored contents)
├── visualizations/     # Charts written by the pipeline
├── reports/            # Run metrics
├── docs/               # Documentation
└── .github/workflows/  # CI (lint, format, tests, pipeline smoke test)
```

## Quick Start

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/saurabhdusane/healthcare-resource-optimization.git
cd healthcare-resource-optimization
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure API credentials**
```bash
cp .env.example .env
# Edit .env with your Reddit/Twitter API keys
cp config/scraper_config.yaml.example config/scraper_config.yaml
```

### Run end-to-end on synthetic data (no credentials required)

The fastest way to see the whole pipeline work. It generates synthetic
NHAMCS-like ER visits plus CDC/Reddit/Twitter samples, then cleans,
feature-engineers, trains an acuity classifier, and writes artifacts:

```bash
pip install -r requirements-ci.txt   # lightweight subset, no scraping deps
python main.py                        # or: make pipeline
```

Outputs:
- `data/raw/*.csv` — generated raw datasets
- `data/processed/*.csv` — cleaned + feature-engineered tables and daily-visit series
- `models/acuity_model.joblib` — trained classifier
- `reports/pipeline_metrics.json` — reproducible run metrics (classifier + forecast backtest)
- `reports/experiments/*.json` — per-run experiment log (params, metrics, git SHA)
- `visualizations/*.png` — confusion matrix, ROC curve, feature importance

Handy shortcuts (see `make help`):

```bash
make data       # only generate synthetic datasets
make test       # run the test suite
make check      # format-check + lint + tests (mirrors CI)
```

### Usage (live data)

**Run Web Scrapers:**

The automated tests only cover the CDC scraper, using a saved sample page, so expect to
adjust the scrapers if the live sites have changed. The Twitter one depends on
`snscrape`, which has had no release since 2023.

```bash
# Individual scrapers
python src/scrapers/cdc_scraper.py
python src/scrapers/reddit_scraper.py
python src/scrapers/twitter_scraper.py

# Automated daily scraping
python src/scrapers/scheduler.py
```

**Execute Analysis:**
```bash
jupyter notebook
# notebooks/01_data_acquisition_guide.ipynb   — data sources & scraping
# notebooks/02_modeling_and_forecasting.ipynb — run the pipeline, inspect models
# notebooks/05_data_cleaning_eda.ipynb        — cleaning & exploratory analysis
```

**Serve the API + dashboard:**
```bash
uvicorn src.api.app:app --reload   # http://127.0.0.1:8000  (or: docker compose up --build)
```
Endpoints: `/` (HTML dashboard), `/forecast?days=14`, `/alerts?days=14`,
`/predict/acuity` (POST), `/metrics`, `/health`. See the
[Dashboard & API Guide](docs/dashboard_implementation.md).

The API is open by default (demo mode). For production, configure via environment
(see `src/config.py`): set `API_KEY` to require an `X-API-Key` header on data
endpoints, and `RATE_LIMIT_PER_MINUTE` to throttle per-client requests (429 when
exceeded). `/health` stays open for liveness probes.

**Generate BI dashboard tables:**
```bash
python -m src.data_processing.dashboard_prep
# tidy CSVs in data/processed/dashboard/ for Tableau / Power BI
```

## Results

All on synthetic data: 20,000 visits over one year, with the default settings. Each range covers four runs with different random seeds (1, 7, 42 and 100).

| Measure | Result | Compared with |
| --- | --- | --- |
| Visit forecast, last 30 days (ARIMA) | Off by 6.6 to 8.3 visits a day, or 10% to 15% | Seasonal baseline: 7.4 to 10.7 visits a day. ARIMA won in two of the four runs. |
| Urgent-visit classifier (XGBoost) | ROC-AUC 0.68 to 0.69 | 0.50 is guessing |
| Urgent-visit classifier, accuracy | About 75% | Always answering "not urgent" also scores about 75%, so use ROC-AUC instead |
| Forecast with news and social signals added | Better in one run of four, by less than 0.1 visits a day | The same forecast without them |

Two things to keep in mind:

- **The patterns are built in.** The generator adds a Monday-evening surge and links insurance status to urgency. Finding them again shows that the code works, not that hospitals behave this way.
- **Results vary with library versions.** Each run saves its own figures in `reports/pipeline_metrics.json`.

The figures in `reports/executive_summary.md` don't come from this code and can't be reproduced with it.

## Documentation

- [**Data Dictionary**](docs/data_dictionary.md): Complete variable definitions
- [**Scraping Methodology**](docs/scraping_methodology.md): Ethical considerations and technical approach
- [**Model Documentation**](docs/model_documentation.md): Algorithms, evaluation, reproducibility
- [**Dashboard & API Guide**](docs/dashboard_implementation.md): API endpoints, BI exports, Docker
- [**Advanced Features**](docs/advanced_features.md): Neural forecaster, drift monitoring, multi-site, orchestration

## Skills Demonstrated

This project showcases:

 **Data Acquisition**: Web scraping, API integration, ETL pipelines  
 **Data Wrangling**: Missing value handling, feature engineering, data validation  
 **Statistical Analysis**: Hypothesis testing (t-test, ANOVA, χ²), correlation, effect sizes  
 **Machine Learning**: Time series forecasting, classification, hyperparameter tuning  
 **NLP**: Sentiment analysis, text cleaning, keyword matching  
 **Data Visualization**: Model evaluation charts, an HTML dashboard  
 **Communication**: Technical documentation  
 **Software Engineering**: Modular code, version control, testing, logging  

## Roadmap

**Phase 1 — Foundation & reproducibility** ✅ _(delivered)_
- [x] Synthetic data generator (run the pipeline with no credentials)
- [x] End-to-end pipeline + CLI (`main.py`) and `Makefile`
- [x] CI (GitHub Actions: black, pylint, pytest, pipeline smoke test) + pre-commit
- [x] Expanded test suite (data generation, cleaning, merge, modeling, pipeline)

**Phase 2 — Modeling depth** ✅ _(delivered)_
- [x] ARIMA + seasonal-naive + neural-MLP forecasters with a chronological backtest (Prophet optional)
- [x] Rolling-origin cross-validation and SARIMAX with exogenous scraped signals (early-warning thesis)
- [x] Hyperparameter tuning (`RandomizedSearchCV`, `--tune`); learnable acuity signal (ROC-AUC ≈ 0.66–0.69)
- [x] Real-data path (`--data-csv`) behind the same pipeline; experiment tracking + `docs/model_documentation.md`
- [x] Richer evaluation: ROC-AUC, confusion matrix, saved plots and JSON reports
- [ ] Deep learning models (LSTM, Transformer) for forecasting _(moved to Phase 4)_

**Phase 3 — Product layer** ✅ _(delivered)_
- [x] FastAPI service (forecast, acuity prediction, alerts, metrics) + HTML dashboard
- [x] `dashboard_prep.py` exporting BI-ready tables for Tableau/Power BI
- [x] Early-warning system with pluggable Slack/email notifications
- [x] Dockerfile + docker-compose

**Phase 4 — Advanced capabilities & scale** ✅ _(delivered)_
- [x] Neural (MLP) forecaster benchmarked against ARIMA in the backtest
- [x] Data-drift monitoring (PSI + KS) with reference profiles, wired into the pipeline
- [x] Multi-hospital (multi-site) data support + per-site dashboard table
- [x] Optional Prefect orchestration (dependency-free flow runner + Prefect adapter)
- [x] Model registry with versioning, production pointer, and rollback
- [x] A/B testing framework for interventions (proportion z-test, Welch t-test, effect sizes)
- [x] Enriched API dashboard with inline-SVG charts (visits trend + feature importance)
- [ ] LSTM / Transformer forecaster _(documented `torch` extension point — kept optional)_

See the [Advanced Features guide](docs/advanced_features.md) for details.

## Acknowledgments

- CDC NHAMCS dataset contributors
- Reddit API and PRAW library developers
- Anthropic Claude for technical guidance
- ASU School of Computing and Augmented Intelligence
