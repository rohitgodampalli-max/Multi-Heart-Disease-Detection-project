# Multi-Heart Disease Risk Assessment System

A modular Machine Learning web application built with **Python**, **Scikit-learn**, and **Streamlit** providing condition-specific cardiovascular risk assessment using validated public UCI datasets.

## Supported Modules (8 Cardiovascular Conditions)

### Active ML Assessment Modules (Validated UCI Datasets)
1. **Coronary Artery Disease (CAD)** — `dataset/heart.csv` (UCI Cleveland Heart Disease, 303 records, 13 features + angiographic severity staging)
2. **Heart Failure** — `dataset/heart_failure.csv` (UCI Heart Failure Clinical Records, 299 records, 12 features)
3. **Arrhythmia** — `dataset/arrhythmia.csv` (UCI Cardiac Arrhythmia, 452 records, 15 ECG & clinical features)
4. **Myocardial Infarction** — `dataset/myocardial_infarction.csv` (UCI Myocardial Infarction Complications, 1,700 records, 24 admission clinical/ECG/lab features)

### Modules Awaiting Validated Datasets
5. **Cardiomyopathy** — Pending validated echocardiography/myocardial cohort dataset
6. **Valvular Heart Disease** — Pending validated Doppler valve gradient/regurgitation cohort dataset
7. **Congenital Heart Disease** — Pending validated pediatric/congenital registry dataset
8. **Hypertensive Heart Disease** — Pending validated longitudinal BP + LVH cohort dataset

> **Medical & Educational Disclaimer:** This project is an educational screening and data-exploration tool, not a medical device. Always consult a qualified healthcare professional for diagnosis or clinical decisions.

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train all active condition models and generate evaluation reports:
   ```bash
   python train_model.py
   ```
3. Launch the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```
