# Credit Card Fraud Detection

Production-style fraud screening project built with Python, Scikit-Learn, Imbalanced-Learn, and Streamlit. The repository contains:

- A full analysis and model-training notebook.
- A trained pipeline export.
- A Streamlit interface for interactive fraud prediction.

## 1. Project Summary

This system predicts whether a payment transaction is likely to be fraudulent using a machine learning pipeline trained on transaction attributes such as:

- Transaction type
- Transaction amount
- Origin and destination balances
- Sender and receiver identifiers

The Streamlit app is designed for quick manual checks, demonstrations, and educational deployment of a fraud detection workflow.

## 2. Key Features

- End-to-end pipeline inference from a saved model.
- Clean form-based input with sample transaction presets.
- Manual Input mode for fully custom transaction entry.
- Clear Form action to instantly reset all fields to manual defaults.
- Probability-based output using model confidence and fraud probability.
- User-friendly risk messaging for normal vs suspicious transactions.
- Notebook workflow for exploration, training, and evaluation.

## 3. Repository Structure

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
    `-- Credit_Card_Fraud_Detection.ipynb
```

## 4. Tech Stack

- Python
- Pandas, NumPy
- Scikit-Learn
- Imbalanced-Learn
- Matplotlib, Seaborn
- Streamlit
- Joblib

## 5. Setup Instructions

### 5.1 Clone and open project

```powershell
git clone <your-repository-url>
cd Credit_Card_Fraud_Detection
```

### 5.2 Create and activate virtual environment (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 5.3 Install dependencies

```powershell
pip install -r requirements.txt
```

## 6. Train and Export Model

1. Open notebook [notebooks/Credit_Card_Fraud_Detection.ipynb](notebooks/Credit_Card_Fraud_Detection.ipynb).
2. Run cells in order to load data, preprocess, train, and evaluate.
3. Ensure model is exported as credit_card_model.pkl inside notebooks folder.

Expected model location for the app:

- notebooks/credit_card_model.pkl

## 7. Run the Streamlit App

```powershell
streamlit run app.py
```

Then open the local URL shown in your terminal, usually:

- http://localhost:8501

### 7.1 App interaction flow

1. Choose a preset from the sample dropdown to auto-fill the form.
2. Choose Manual Input to type all values yourself.
3. Your typed values are preserved while staying on the same selection.
4. Use Clear Form to reset all fields back to Manual Input defaults.
5. Click Predict Now to get classification, confidence, and fraud probability.

## 8. Input Schema Expected by the Model

The inference pipeline expects exactly these columns and order:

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

## 9. Troubleshooting

### Model file not found

If the app shows a model loading error, confirm:

- The file exists at notebooks/credit_card_model.pkl.
- You launched Streamlit from the project root directory.

### Memory error during training

For very large imbalanced data, training may fail with MemoryError. Use a memory-safe strategy in the notebook:

- Under-sample majority class before SMOTE.
- Use moderate SMOTE ratio instead of full balancing.
- Reduce model complexity and parallel workers if needed.

## 10. Future Improvements

- Add threshold tuning for precision and recall trade-offs.
- Add model versioning and experiment tracking.
- Add automated tests for app input validation and inference.
- Add containerized deployment configuration.

## 11. Author

Kavindu Chamod
