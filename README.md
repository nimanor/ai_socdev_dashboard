**AI-Driven Interactive Dashboard for Socioeconomic Development: Visualizing Trends, Predicting Outcomes, and Enhancing Data-Driven Decision-Making**

Overview:
This project develops and evaluates a human-centred AI dashboard designed to enhance decision-making in socioeconomic contexts.

The system integrates:
- Visual analytics
- Time-series forecasting (Prophet and regression)
- Explainable AI design principles
- Human-centred usability evaluation

The dashboard is demonstrated using a case study of Global Education Indicators (youth literacy, secondary enrolment, primary completion) for Brazil, Indonesia, Mexico, Turkey, and South Africa (2000–2023), sourced from the World Bank WDI database.

The project follows a Design Science Research (DSR) structure with three studies examining layout clarity, forecast interpretability, and calibrated trust, culminating in a validated human-centred AI design framework.

Aims and Contributions:
- Build an end-to-end, transparent data pipeline for socioeconomic forecasting.
- Integrate interpretable ML forecasts into an interactive Streamlit dashboard.
- Evaluate clarity, trust, and usability through three staged user studies.
- Produce a reproducible, generalisable design framework for trustworthy AI dashboards.

ai-socdev-dashboard/
│
├── app/
│   ├── education_forecasts.csv        
│   ├── forecast_model.py
│   ├── study2_dashboard.py
│   └── study3_dashboard.py
│
├── data_raw/                           # Contains original World Bank CSV downloads.
│
├── data_clean/
│   ├── merge_data.ipynb
│   ├── education_coverage_matrix.csv
│   ├── education_coverage_counts.csv
│   ├── education_clean.csv
│   └── education_clean_forecast.csv
│
├── figures/                           # Contains figures.
│
├── evaluation/
│   ├── Study_1_dashboards.ipynb
│
│   ├── study2_analysis.ipynb
│   ├── study2_feedback.xlsx
│
│   ├── study_3_analysis.ipynb
│   ├── Study_3_results.csv
│   ├── Study_3_Form_Responses.csv
│
│   ├── Study_1_Google_Forms.pdf
│   └── Study_3_Google_Forms.pdf
│
│   └── data/
│       ├── study1_responses.csv
│       └── study1_analysis.ipynb
│
├── requirements.txt
└── README.md

Reproducibility Guide:
1. Data Cleaning
Run:
data_clean/merge_data.ipynb

This notebook cleans the raw World Bank data, creates long-format datasets and generates coverage matrices and summary files.

2. Forecast Generation
Run the forecasting script:
python app/forecast_model.py

This produces updated forecasts saved in education_forecasts.csv.

3. Dashboard Execution
Use Streamlit to launch either dashboards.
Study 2:
streamlit run app/study2_dashboard.py

Study 3:
streamlit run app/study3_dashboard.py

This will open the dashboard in your browser.

4. Evaluation Analysis
Reproduce the findings in the dissertation using:

Study 1: evaluation/Study_1_dashboards.ipynb
         data/study1_analysis.ipynb

Study 2: evaluation/study2_analysis.ipynb

Study 3: evaluation/study_3_analysis.ipynb

These regenerate the figures, SUS scores, and summary tables.

This project was developed and tested on Python 3.12.2 (macOS).

Author:
Nima Nor
MSc Data Science
City St George's, University of London