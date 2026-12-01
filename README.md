# NYC Traffic Safety Decision Support

An interactive research dashboard examining where New York City should prioritize traffic safety investigations, which recorded collision characteristics are associated with injuries, and whether machine learning forecasts improve geographic prioritization.

## Findings

- Historical injury-based ranking captured 9,647 subsequent recorded injuries versus 9,345 with collision-frequency ranking at the same capacity of 25 areas per month (2024–2025).
- 44 adjusted injury associations passed the replication screen. Statistical associations are not causal estimates.
- None of the three validation-selected machine learning forecasting models met all practical acceptance criteria.
- Nine alternative resource allocations illustrate trade-offs in injury coverage by road-user group. The dashboard includes 59 local safety profiles and 173 investigation recommendations.

## Explore the dashboard

Start with Overview and follow the pages in order. Each analytical page explains the research question, how the results were obtained, how to interpret the findings, and how they can inform community safety investigations. Expand the original notebook figures when you want to see the study’s unchanged visualizations.

| Page | Purpose |
|---|---|
| Overview | Research questions, answers, historical injuries and fatalities |
| Descriptive analytics | Seasonal, hourly and road-user patterns |
| Geographic priorities | Interactive grid-center map, January 2026 priorities and historical ranking evaluation |
| Diagnostic analytics | Adjusted associations, uncertainty, model comparison and ablation |
| Predictive analytics | Retrospective forecasts, baseline comparisons, recorded MLP training losses and proposed RNN experiments |
| Resource allocation | Nine evaluated objectives, local investigation profiles, CSV downloads and capacity sensitivity |
| Methodology | Data quality, verification, hypotheses, adaptive feedback, limitations and original output downloads |

## Run locally

Python 3.11 or 3.12 recommended. From the repository directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501` if the browser does not open automatically. Stop the server with Ctrl+C. No API keys, model training, original raw dataset or notebook execution are required. The optional street basemap requires internet; disable it for the coordinate-only map.

## Deploy

Create a public GitHub repository, push these files, and sign in to [Streamlit Community Cloud](https://share.streamlit.io/). Create an app from an existing repository, select branch `main`, and use `app.py` as the main file. Select Python 3.12 if offered. Choose an available `streamlit.app` subdomain. The app has no required secrets. See [deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Data provenance

Source: [NYPD Motor Vehicle Collisions – Crashes](https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95), NYC Open Data. Snapshot downloaded November 24, 2026; 2,307,963 records and 29 original columns, July 1, 2012–November 21, 2026. This dashboard contains 110 unchanged research output files (83 CSV tables, 26 PNG figures and one calibration JSON) copied directly from the supplied `NYC_Collisions(2).zip`, run `20261201_121551_377040` (December 1, 2026). `data/manifest.json` records each original relative export path, byte count and SHA-256 checksum. `data/metadata.json` is separate application metadata, not a replacement for a research output. Interactive views filter, label and format the archived results without changing the files. The Methodology page allows downloading individual original files. No collision-level raw records, fitted model binaries or private credentials are included. Detailed collision-ID discrepancy exports, individual grid-month test prediction rows and other nonessential artifacts remain in the original research archive.

The study uses three injury-count outcomes (pedestrians, cyclists, motorists). Fatalities and total reported injuries are supporting measures. Diagnostic models estimate outcomes conditional on a recorded collision; forecasting models estimate one-month-ahead mapped counts. Geographic profiles use 2023–2025 records; the planning lists use information through December 2025. Allocation coverage comes from the retrospective 2024–2025 evaluation and is not calculated from the fixed January 2026 list.

## Future research and model reuse

The original archive contains three fitted diagnostic models, three fitted forecasting models (pedestrian and cyclist SVR, motorist histogram gradient boosting), and calibration factors in `08_Trained_Models`. The fitted models can potentially be reused for one-month-ahead inference without retraining, provided the original feature definitions, recent validated collision history, calibration and compatible software are available. The original environment reports scikit-learn 1.9.1. No inference latency was benchmarked and no live forecasting is enabled here: none of the selected forecasting models met all acceptance criteria. A multi-year forecast without updated observations would require a separate validated methodology.

A proposed extension compares SimpleRNN, LSTM and GRU with the historical baselines and MLPs. Recurrent architectures process ordered monthly histories and may capture temporal dependencies; gated architectures may retain longer-term patterns. Improvements are not established. Future evaluation should use chronological splits, matched observations, new evaluation periods where available, and the same practical acceptance criteria.

## Limitations

Police-reported data only, geographic missingness, changing reporting practices, unknown travel exposure and intervention effectiveness. Revised evaluation periods were previously inspected; the evaluation is retrospective. Grid centers and frequently recorded streets are not verified crash sites. Injury capture measures the fraction of recorded injuries occurring in prioritized areas, not prevented injuries. This is research decision support, not a live safety alert, intervention-effectiveness estimate or operational dispatch tool. The original source terms govern the source data.
