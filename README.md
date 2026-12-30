# FloodML: Predicting River Flood Days on the Severn and the Brahmaputra

MSc Data Science and Analytics (with Advanced Research) final project, University of Hertfordshire (7COM1075).
Author: Hariharaan Murugesan Salaja

This project uses machine learning on open weather data to predict flood days on two contrasting rivers:

- **River Severn at Bewdley, UK** (temperate, floods mainly in winter)
- **Brahmaputra at Guwahati, Assam, India** (monsoon, floods mainly in summer)

It also runs a **two-way transfer test**: a model trained on one river is tested on the other.

---

## Research questions

1. How well can a Random Forest predict flood days on each river from rainfall, temperature and soil moisture?
2. Does a model trained on one river work on the other, in both directions?
3. If transfer fails, why?

---

## Data

| Source | What it gives | Use in this project |
|---|---|---|
| [GloFAS v4](https://ewds.climate.copernicus.eu/) (Copernicus Emergency Management Service) | Modelled daily river discharge (m³/s), about 5 km grid | River flow and flood labels |
| [Open-Meteo Historical Weather API](https://open-meteo.com/) (ERA5) | Daily rain (mm), temperature (°C), soil moisture (m³/m³) | Model inputs, averaged over 8 Severn and 13 Brahmaputra points |

- Period: 1 Jan 2000 to 30 Dec 2024 (9,131 days per river)
- GloFAS dates are shifted back one day, because each value describes the day before its date
- The grid cell with the highest mean flow is used as the main river

**The data files are not included in this repository** because of their size and licence terms. To get them:

1. Register for a free Copernicus account and save your own API key in `~/.cdsapirc` (never commit this file).
2. Download GloFAS v4 historical discharge for each catchment into `data/raw/severn/` and `data/raw/brahmaputra/`.
3. Download Open-Meteo daily data for the catchment points into `data/raw/openmeteo/`.

Contains modified Copernicus Emergency Management Service information (2000–2024).

---

## Method

- **Flood day:** discharge above the 95th percentile of the training years (2000–2019)
- **Split by date:** train 2000–2019 (7,305 days), test 2020–2024 (1,826 days), no shuffling
- **Model:** `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)`, with `min_samples_leaf=20` from notebook 04
- **History inputs:** rain over the previous 3, 7 and 10 days and yesterday's soil moisture, all built with `shift(1)` so the model never sees the future
- **Scores:** TP, FN, FP, TN, precision, recall and F1 on flood days
- **Baselines:** "always no flood" and persistence (copy yesterday's flood label)

---

## Results (test years 2020–2024, F1 on flood days)

### Within each river

| Model | Severn | Brahmaputra |
|---|---|---|
| Always no flood | 0.000 | 0.000 |
| Persistence (yesterday's label) | **0.819** | **0.860** |
| First Random Forest (same-day inputs) | 0.339 | 0.292 |
| Same-day inputs + leaf limit | 0.340 | 0.364 |
| With previous days' rain + leaf limit | 0.438 | 0.563 |

### Transfer between rivers

| Inputs | Severn local | Brahmaputra → Severn | Brahmaputra local | Severn → Brahmaputra |
|---|---|---|---|---|
| A: raw | 0.438 | 0.000 | 0.563 | 0.285 |
| B: scaled to each river | 0.438 | 0.464 | 0.561 | 0.234 |
| C: scaled, no temperature | 0.422 | **0.522** | 0.540 | 0.230 |

### Main findings

- The models caught most flood days but stayed below persistence, because they predict the same day and do not use past river flow.
- With raw inputs, transfer failed both ways. The Brahmaputra model gave no warnings at all on the Severn (accuracy 0.918, recall 0).
- Scaling each river's inputs to its own climate fixed Brahmaputra → Severn, but not Severn → Brahmaputra. Transfer was **asymmetric**.
- With only two rivers, these results are a case study, not a general rule.

---

## Repository structure

```
FloodML/
├── data/                  (not included; see Data section)
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_load_data.ipynb
│   ├── 02_clean_and_split.ipynb
│   ├── 03_first_model_and_errors.ipynb
│   ├── 04_model_with_history.ipynb
│   ├── 05_transfer_test.ipynb
│   └── 06_why_transfer_failed.ipynb
├── figures/
├── results/
├── .gitignore
└── README.md
```

| Notebook | What it does | Main outputs |
|---|---|---|
| 01_load_data | Loads GloFAS and Open-Meteo files, joins them by date, plots both rivers | `data/processed/*_joined.csv` |
| 02_clean_and_split | Data checks, flood threshold, date split | `data/processed/*_clean.csv`, figures |
| 03_first_model_and_errors | Baselines and first Random Forest | `results/first_model_errors.csv` |
| 04_model_with_history | Adds previous days' rain and the leaf limit | `results/model_with_history_errors.csv` |
| 05_transfer_test | Tests each river's model on the other | `results/transfer_errors.csv` |
| 06_why_transfer_failed | Transfer with scaled inputs, with and without temperature | `results/transfer_scaled_errors.csv` |

---

## How to run

1. Install the packages below (Anaconda is the easiest way).
2. Download the data into `data/raw/` as described above.
3. Open Jupyter from the `notebooks` folder.
4. Run the notebooks **in order, 01 to 06**. Each one reads the files the previous one saved.

### Package versions used

| Package | Version |
|---|---|
| Python | 3.11.17 |
| pandas | 3.0.6 |
| NumPy | 2.4.6 |
| matplotlib | 3.11.2 |
| scikit-learn | 1.9.1 |
| xarray | 2026.9.0 |

---

## Limitations

- GloFAS discharge is modelled, not measured at a gauge.
- One test period (2020–2024) and no time-series cross-validation.
- Same-day detection only, with no lead time.
- Only two rivers and one model type (Random Forest).

## Future work

- Predict 1–3 days ahead
- Use a separate validation period or time-series cross-validation
- Test more river pairs, including rivers with similar climates
- Use gauge data where it is available

---

## Licence and credits

Code: for academic assessment at the University of Hertfordshire.
Data: Copernicus Emergency Management Service (GloFAS) and Open-Meteo (ERA5, CC BY 4.0).