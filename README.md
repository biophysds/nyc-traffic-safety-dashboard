# NYC Traffic Safety Decision Support

A standalone interactive presentation of a graduate analytics study of police-reported motor vehicle collisions in New York City. The application presents the December 8, 2026 research run as a self-contained investigation of injury burden, geographic and temporal priorities, statistical associations, forecasting, and street improvement outcomes.

**Live application:** [NYC Traffic Safety Decision Support](https://nyc-traffic-safety-dashboard-ltyaip9admnzhrynkvkctc.streamlit.app)

## Research objective

Identify where, when and how NYC communities should investigate traffic safety problems for pedestrians, cyclists and motorists, and determine whether statistical and forecasting methods improve the allocation of limited investigation resources. The project connects historical injury evidence to specific locations, proposed safety reviews and measurable follow-up outcomes. It evaluates models by their practical value, not prediction accuracy alone.

## Research questions

1. Which intersections and street segments should be prioritized for pedestrian, cyclist and motorist safety investigations, and during which seasons, days and hours?
2. Which geographic, temporal, vehicle and reported contributing characteristics are associated with injuries, and what location-specific safety measures warrant investigation?
3. Can historical collision patterns anticipate subsequent injury concentrations and improve geographic resource allocation, including at individual intersections?

## Findings and conclusions

### RQ1 — Location and timing

The preferred historical ranking strategy depends on geographic resolution. At a capacity of 25 locations per month in the retrospective evaluation:

| Geographic scale | Injury ranking | Collision-frequency ranking | Preferred |
|---|---:|---:|---|
| 1 km grid | 9,647 | 9,345 | Injury burden |
| Intersection | 489 | 558 | Collision frequency |
| Street segment | 719 | 830 | Collision frequency |

Values are subsequent recorded injuries within selected locations, not injuries prevented. The refined H1 is supported at grid scale and contradicted at the two finer scales; the original composite-ranking hypothesis is not supported.

During 2021–2025, 177,066 of 487,931 collision records (36.3%) matched intersection candidates and 65,373 (13.4%) matched street segments; these assignments may overlap. Recent rankings contain 25,004 intersections and 9,587 street segments. Twelve of 47 development-selected temporal windows passed the recurrence screen. Seven supported full-day seasonal review entries concern motorists; narrow exact-hour peaks remain descriptive.

Examples from the 2023–2025 location profiles:

| Location | Road user | Injuries | Descriptive joint peak |
|---|---|---:|---|
| Avenue of the Americas & W 34 St, Manhattan | Pedestrians | 16 | Winter, Wednesday, 4–5 PM |
| 2 Ave & E 60 St / Queensboro Bridge Exit, Manhattan | Cyclists | 13 | Fall, Monday, 8–9 AM |
| Cross Island Parkway & Linden Boulevard area, Queens | Motorists | 57 | Summer, Friday, noon–1 PM |

The location explorer identifies additional matched streets and intersections, with exact coordinates and evidence strength. Descriptive peaks are not validated future high-risk hours.

### RQ2 — Collision characteristics and solutions

Forty-four adjusted citywide associations replicated across historical periods. Reported failure to yield was associated with approximately three times the expected pedestrian injury count; afternoon versus overnight collisions with approximately 2.07 times the expected pedestrian injury count; and unsafe speed with approximately 1.73 times the expected motorist injury count. These are conditional associations, not causal effects.

No local contributing-factor association independently replicated. The 82 local road-user action profiles therefore distinguish descriptive evidence from statistically replicated citywide findings. Suggested actions include investigating crossing operations, turning conflicts, bicycle infrastructure and speed management.

Four documented projects qualified for exploratory matched outcome comparisons. All had lower recorded total injuries afterward, but only two improved relative to their comparison locations. The project sample is too small for the prescribed project-level bootstrap intervals.

| Documented project | Annualized before | Post-year | Difference in changes |
|---|---:|---:|---:|
| Belmont Ave & Pennsylvania Ave | 4 | 2 | −4.0 |
| Kings Highway markings | 7 | 2 | −3.5 |
| Fordham Area Bike Network Phase II | 4 | 2 | +1.0 |
| 96th Street bus lanes | 3 | 2 | +2.5 |

Negative values indicate more favorable changes relative to the matched comparison; these are not causal treatment estimates. H2 is supported citywide under the replication criteria, but local replication was not established.

### RQ3 — Forecasting

None of the 15 selected forecasting outcomes passed all practical acceptance criteria: 0/3 grid conventional, 0/6 local conventional and 0/6 recurrent. The intersection cyclist recurrent forecast improved MAE by 17.25% but underestimated aggregate injuries by 42.18%. H3 is not supported. Historical baselines remain the planning reference; the two saved recurrent models can be run in the experimental laboratory, not as recommended operational forecasts.

### Community value

The study provides a framework for identifying named locations, selecting appropriate safety investigations, choosing a resource-allocation objective and evaluating outcomes afterward. For example, the vulnerable-road-user grid allocation increases cyclist injury coverage from 13.49% to 17.01%, at the cost of lower overall coverage. Different safety objectives require explicit trade-offs.

The findings support scale-appropriate historical prioritization, local descriptive evidence, replicated citywide associations and ongoing intervention evaluation. More complex models do not necessarily add operational value.

## Research design

| Component | Method |
|---|---|
| Outcomes | Pedestrian, cyclist and motorist injury counts; fatalities and crashes are supporting outcomes |
| Geographic analysis | 1 km UTM Zone 18N grids, named intersection candidates and road segments |
| Diagnosis | Count regression, random forest, boosting, supplementary occurrence classification, replication, feature ablation and training-size sensitivity |
| Forecasting | Historical baselines, linear/count models, ensembles, SVR, MLP, SimpleRNN, LSTM and GRU |
| Validation | Chronological development/validation, retrospective 2024–2025 evaluation, uncertainty and stability checks |
| Intervention evaluation | Matched location pre/post comparisons, including pretrend differences |
| Prescriptive analysis | Equal-capacity rankings, nine grid resource-allocation strategies and local review schedules |

The complete source snapshot is used for data preparation. Model-specific subsets, computational caps, chronological splits and selected parameters are recorded in the original tables and public settings view. No untouched prospective test period remains.

## Data and reproducibility

The primary source is [NYPD Motor Vehicle Collisions – Crashes](https://data.cityofnewyork.us/d/h9gi-nx95), downloaded November 24, 2026 (2,307,963 records, 29 columns, July 2012–November 2026). The main diagnostic period is 2021–2025. Supplemental source snapshots and their availability are documented in the exported research tables.

The application uses original aggregate artifacts from run `20261208_140703_626725`. Tables, figures, panels, checkpoints and calibration files are copied without changing their contents. The release manifest identifies the original source path, byte size and SHA-256 checksum of each copied artifact. `data/manifest.json` is the original Streamlit export manifest. Interactive charts and filtered downloads are calculated from the saved tables; the underlying files are read-only.

The full collision CSV, cleaned collision-level data, collision-level assignments, free-text category audit, original local-machine metadata and individual collision discrepancy or unstable-prediction examples are not distributed in this repository. The public `study_settings.json` is a separately labeled projection of the original research configuration with the private input path omitted. The original export manifest and supplemental source inventory are included, as are the report-quality PDF figures. The public source remains available from NYC Open Data. No source downloads or model training are required to launch the app.

## Application

[Open the deployed application](https://nyc-traffic-safety-dashboard-ltyaip9admnzhrynkvkctc.streamlit.app).


The navigation covers research overview, data preparation, descriptive patterns, geographic ranking, intersection/street exploration, time windows, diagnostic analysis, conventional forecasts, neural networks, intervention outcomes, community action plans, allocation and conclusions. Each section includes original tables or figures where applicable. The final page includes a searchable artifact library with every distributed original file, including original report PDFs, aggregate Parquet panels and model files. The source manifest distinguishes original research artifacts from application-specific derivatives.

All 14 fitted model artifacts are included for reproducibility. The recurrent inference section uses a lightweight NumPy implementation of the saved grid LSTM and intersection SimpleRNN, including the original preprocessing, output scaling and calibration. The separate `inference/` tensors are serving derivatives of the unchanged `.pt` checkpoints. Both models failed the full acceptance screen; inference is experimental rather than an operational safety forecast. Original conventional joblib files are available for download but are not executed by the application. Their training environment used scikit-learn 1.9.1; deserialization requires a compatible environment. Only load trusted model files.

The recurrent laboratory supports original aggregate monthly history or a small CSV of consecutive historical months for an eligible location. Uploaded counts must follow the study definitions; the app does not process or geocode raw collision records. Uploads are processed in memory by the server, are not written into the repository, and should not contain personal information.

## Limitations

The data describe police-reported collisions and are affected by historical reporting changes. Location matching is incomplete and uses current road geometry. Individual travel exposure is unavailable. Observed peaks are not guaranteed to recur; associations and intervention comparisons do not establish causation. The four-project intervention sample does not establish general effectiveness. Recorded injuries captured by a ranking are not injuries prevented. Forecasting evaluation is retrospective.

## Deployment

Streamlit Community Cloud: repository `biophysds/nyc-traffic-safety-dashboard`, branch `main`, entry point `app.py`. Python 3.12 is recommended. Dependencies are specified in `requirements.txt`; no secrets or external service credentials are required. The map basemap requires browser connectivity.

## Repository structure

- `app.py` — navigation and application configuration
- `views.py` — research pages and interactive analysis
- `research.py` — data access, formatting, maps and original-artifact access
- `recurrent.py` — saved recurrent inference and input validation
- `data/` — original research tables, figures and aggregate monthly panels
- `models/` — original trained model artifacts and calibration
- `inference/` — derived tensor representations for lightweight inference
- `release_manifest.json` — source artifact integrity inventory
- `study_settings.json` — public study configuration, with private input path omitted
