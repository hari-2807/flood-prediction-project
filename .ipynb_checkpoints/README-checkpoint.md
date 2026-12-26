# 🌊 FloodML: Can a flood model cross continents?

**Predicting river flood days with machine learning on the River Severn (UK) and the Brahmaputra (India), and testing whether a model trained on one river works on the other.**

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-orange)
![Data](https://img.shields.io/badge/Data-GloFAS%20v4%20%7C%20Open--Meteo-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

MSc Data Science and Analytics (with Advanced Research) final project, University of Hertfordshire (7COM1075), 2026.

---

## Overview

Floods are costly, and many flood-prone regions, such as Assam in north-east India, have few river gauges with open data. If a flood model trained on a well-measured river could be **borrowed** by another river, places with little data could still get warnings.

This project tests that idea on two rivers that could hardly be more different:

| | River Severn at Bewdley (UK) | Brahmaputra at Guwahati (India) |
|---|---|---|
| Typical flow | about 49 m³/s | about 14,400 m³/s |
| Flood season | Winter | Summer monsoon |
| Flood type | Fast: peaks a day after heavy rain | Slow: builds over weeks of monsoon rain |

**Research question:** how well can a machine learning model predict flood days from open weather data within each river, and how well does it transfer between them?

---

## Key results

All scores are **F1 on flood days** over the unseen test years 2020–2024.

| Model | Severn | Brahmaputra |
|---|---|---|
| Always "no flood" (baseline) | 0.000 *(92% accuracy!)* | 0.000 *(95% accuracy!)* |
| Persistence: today = yesterday (baseline) | **0.819** | **0.860** |
| Random Forest, same-day weather | 0.339 | 0.292 |
| Random Forest + previous days' rain and soil | 0.438 | 0.563 |
| **Transfer**, raw inputs | 0.000 *(from Brahmaputra)* | 0.285 *(from Severn)* |
| **Transfer**, inputs scaled to each river | **0.522** *(from Brahmaputra)* | 0.230 *(from Severn)* |

**What this shows:**
- 📉 **Accuracy misleads** for rare floods: a model that never warns still scores 92–95%.
- 🌧️ **Past rain and wet ground matter most:** multi-day rainfall and soil moisture beat same-day weather.
- 🔁 **Transfer works only one way.** Once inputs were scaled to each river's normal range, the Brahmaputra model worked on the Severn, but the Severn model still failed on the Brahmaputra, because the Severn's data never shows a slow monsoon flood.
- **Takeaway:** a flood model can be moved to another river only if the two rivers **flood in a similar way**, not just if their numbers are put on the same scale.

<p align="center">
  <img src="figures/transfer_f1.png" width="720" alt="F1 of persistence, local and transferred models on each river">
</p>

---

## Method

```
GloFAS river flow ─┐
                   ├─► join by date ─► check & clean ─► flood label (95th percentile)
Open-Meteo weather ┘                                        │
                                                            ▼
               date split: train 2000–2019 │ test 2020–2024
                                                            │
                     ┌──────────────────────────────────────┤
                     ▼                                      ▼
        Random Forest within each river           Transfer: train on one river,
        (vs. always-no-flood & persistence)       test on the other (raw & scaled)
```

- **Data:** 9,131 days per river (1 Jan 2000 – 30 Dec 2024).
- **Flood day:** discharge above the **95th percentile of the training years** (Severn 120 m³/s, Brahmaputra 37,715 m³/s).
- **Split:** by date with no shuffling, so the model never sees the future (7,305 training days, 1,826 test days).
- **Inputs:** rain, temperature and soil moisture, plus **rain over the previous 3, 7 and 10 days** and **yesterday's soil moisture**. All history inputs use only earlier days, so there's no leakage.
- **Model:** `RandomForestClassifier(n_estimators=200, min_samples_leaf=20, class_weight="balanced", random_state=42)`.
- **Measures:** TP / FN / FP / TN, precision, recall and F1, computed by a custom function checked against scikit-learn.
- **Framework:** CRISP-DM.

---

## Repository structure

```
FloodML/
├── notebooks/
│   ├── 01_load_data.ipynb               # load GloFAS + Open-Meteo, join by date
│   ├── 02_clean_and_split.ipynb         # checks, cleaning, flood label, split, Figures 1–2
│   ├── 03_first_model_and_errors.ipynb  # baselines + first Random Forest, error analysis
│   ├── 04_model_with_history.ipynb      # adds previous days' rain and soil moisture
│   ├── 05_transfer_test.ipynb           # train on one river, test on the other
│   └── 06_why_transfer_failed.ipynb     # raw vs scaled vs scaled-without-temperature
├── figures/                             # all plots used in the report
├── results/                             # result tables as CSV
├── data/                                # not included (see below)
└── README.md
```

---

## Getting started

### 1. Install
```bash
pip install pandas numpy matplotlib scikit-learn xarray netCDF4
```

### 2. Data (included in this repository)
The raw data used in the project is included, so the notebooks run without any download.

| Source | What | Licence |
|---|---|---|
| [GloFAS v4 historical](https://ewds.climate.copernicus.eu/) (Copernicus EWDS) | Daily river discharge | CEMS-FLOODS licence |
| [Open-Meteo Historical Weather API](https://open-meteo.com/) (ERA5-based) | Daily rain, temperature, soil moisture (catchment points: 8 Severn, 13 Brahmaputra) | CC BY 4.0, non-commercial |

Files:
```
data/raw/severn/glofas_*.nc
data/raw/brahmaputra/glofas_*.nc
data/raw/openmeteo/openmeteo_severn_catchment_2000_2024.csv
data/raw/openmeteo/openmeteo_brahmaputra_catchment_2000_2024.csv
data/processed/                      # created by notebooks 01 and 02
```

> Reuse of this data must keep the attribution: *"Contains modified Copernicus Emergency Management Service information 2026"* and *"Weather data from Open-Meteo (ERA5), CC BY 4.0"*. Open-Meteo data is for non-commercial use.

### 3. Run
Open the notebooks folder and run **01 → 06 in order** (Kernel → Restart & Run All). Each notebook saves the files the next one needs, and writes its results to `results/` and `figures/`.

---

## Limitations

- **No lead time:** the models detect floods on the same day, so they don't give an early warning yet.
- **Modelled flow:** GloFAS is a model output, not gauge measurements.
- **Two rivers only:** the results are a case study, not a general rule.
- **One model type** with untuned settings, and no time-series cross-validation.

## Future work

- Predict floods **1–3 days ahead**
- Test **more river pairs**, including similar ones
- Add **catchment attributes** or fine-tune with a little local data
- Use **gauge observations** where available

---

## Acknowledgements and attribution

- Supervisor: **Dr Tamie Salter**, University of Hertfordshire.
- Contains modified Copernicus Emergency Management Service information 2026.
- Weather data from Open-Meteo (ERA5), CC BY 4.0.

## Author

**Hariharaan Murugesan Salaja**, MSc Data Science and Analytics, University of Hertfordshire