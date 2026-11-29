# Solar PV Inverter Analysis

Python Capstone Project | Digital University Kerala

## About the Project

Our project focuses on analysing solar power generation data to understand inverter performance and identify possible faults.

We used Python to clean the data, calculate DC-to-AC power ratios, study temperature effects and compare inverter performance.

## Dataset

We used the [Solar Power Generation Data](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data) available on Kaggle.

The project currently uses Plant 1 generation and weather sensor data.

## What We Implemented

- **Q1–Q3:** Data validation, cleaning, fault logging and inverter diagnostics.
- **Q4–Q6:** Power-ratio calculations, temperature-based fault screening and regression analysis using NumPy.
- **Q7–Q9:** Daily yield analysis, missing readings, pivot tables and inverter ranking using Pandas.

Q10–Q12, involving visualizations and an interactive dashboard, are still pending.

## How to Run

First, install the required packages:

```bash
pip install -r requirements.txt
```

Place `Plant_1_Generation_Data.csv` and `Plant_1_Weather_Sensor_Data.csv` inside `data/raw`.

Then run:

```bash
python run_pipeline.py --input data/raw/Plant_1_Generation_Data.csv --weather data/raw/Plant_1_Weather_Sensor_Data.csv --output-dir data/processed --report-dir reports --dc-scale-factor 10.0
```

The program creates a cleaned dataset, an audit log and analysis reports.

## Results

We processed 68,778 generation records and obtained 38,376 cleaned daylight readings from 22 inverters.

The regression model gave an R² of **0.9604**. We also identified 13,178 readings with module temperatures above 45°C.

The scaling factor of 10 used for Plant 1 is an assumption based on the observed data, not a verified calibration. The regression results do not independently establish thermal derating.

## Team

- **Afrah Zarin S:** Q1–Q3, data cleaning and diagnostics
- **Ike Reji Mathew:** Q4–Q9, data analysis and pipeline integration
- **Vikas Beniwal:** Q10–Q12, visualization (pending)

## Current Status

The Q1–Q9 pipeline is working and has been tested with real solar data. The remaining visualization work is not yet integrated.