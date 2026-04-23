# Credit Card Fraud Detection

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Model-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-success)

An end-to-end fraud detection project that combines data exploration, model training, and interactive inference in a clean Streamlit interface.

## Overview

This project classifies financial transactions as Normal or Fraud using a Scikit-Learn pipeline trained on transaction behavior patterns.

It includes:

- Exploratory analysis and training workflow in a notebook.
- A memory-safe imbalanced-learning strategy for large datasets.
- A Streamlit app for real-time prediction with confidence metrics.

## Why This Project

- Demonstrates practical ML workflow from raw data to deployment-ready UI.
- Handles class imbalance using under-sampling + SMOTE.
- Provides user-friendly prediction UX suitable for demos and internship portfolios.

## Feature Highlights

- Real-time transaction fraud prediction.
- Preset sample cards for fast demo scenarios.
- Manual Input mode for custom transaction entry.
- Clear Form button to reset inputs instantly.
- Confidence Score and Fraud Probability display.
- Clean, form-driven UI with technical preview table.

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-Learn
- Imbalanced-Learn
- Matplotlib, Seaborn
- Streamlit
- Joblib

## Project Structure

```text
Credit_Card_Fraud_Detection/
|-- app.py
|-- main.py
|-- README.md
|-- requirements.txt
|-- pyproject.toml
|-- data/
|   `-- AIML Dataset.csv
`-- notebooks/
    |-- Credit_Card_Fraud_Detection.ipynb
    `-- credit_card_model.pkl   # generated after training
```

## Quick Start

1. Clone the repository.

```powershell
git clone <your-repository-url>
cd Credit_Card_Fraud_Detection
```

2. Create and activate virtual environment (Windows).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies.

```powershell
pip install -r requirements.txt
```

4. Train and export the model.

- Open [notebooks/Credit_Card_Fraud_Detection.ipynb](notebooks/Credit_Card_Fraud_Detection.ipynb).
- Run cells from top to bottom.
- Ensure the model is saved as notebooks/credit_card_model.pkl.

5. Run the Streamlit app.

```powershell
streamlit run app.py
```

Open the URL shown in terminal, usually http://localhost:8501.

## App Usage Flow

1. Select a sample transaction card to auto-fill values.
2. Select Manual Input to type values yourself.
3. Edit fields and click Predict Now.
4. Use Clear Form to return to manual defaults.
5. Read result label, confidence, and fraud probability.

## Model Input Schema

The prediction pipeline expects this exact column order:

```python
[
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
]
```

## Troubleshooting

### Model file not found

If the app cannot load the model:

- Confirm notebooks/credit_card_model.pkl exists.
- Start Streamlit from the project root folder.

### MemoryError while training

For very large and imbalanced data:

- Under-sample majority class before SMOTE.
- Use moderate SMOTE ratio.
- Reduce estimator count and n_jobs if RAM is limited.

## Roadmap

- Add threshold tuning UI for precision/recall control.
- Add model versioning and experiment tracking.
- Add automated tests for input validation and inference.
- Add Docker support for easier deployment.

## Author

Kavindu Chamod
