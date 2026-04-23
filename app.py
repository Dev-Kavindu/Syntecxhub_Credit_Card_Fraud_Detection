from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="🛡️", layout="centered")

MODEL_INPUT_COLUMNS = [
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

TYPE_OPTIONS = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

SAMPLE_TRANSACTIONS = {
    "Manual Input": {
        "step": 0,
        "type": "PAYMENT",
        "amount": 0.0,
        "nameOrig": "",
        "oldbalanceOrg": 0.0,
        "newbalanceOrig": 0.0,
        "nameDest": "",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    },
    "Normal: Low-Value Shop Payment": {
        "step": 1,
        "type": "PAYMENT",
        "amount": 149.62,
        "nameOrig": "C1231006815",
        "oldbalanceOrg": 21182.0,
        "newbalanceOrig": 21032.38,
        "nameDest": "M1979787155",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    },
    "Fraud: Suspicious High-Value Transfer": {
        "step": 212,
        "type": "TRANSFER",
        "amount": 2806.0,
        "nameOrig": "C1666544295",
        "oldbalanceOrg": 2806.0,
        "newbalanceOrig": 0.0,
        "nameDest": "C1305486145",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 2806.0,
    },
    "Fraud: Unusual Large Cash Out": {
        "step": 212,
        "type": "CASH_OUT",
        "amount": 2806.0,
        "nameOrig": "C1271034888",
        "oldbalanceOrg": 2806.0,
        "newbalanceOrig": 0.0,
        "nameDest": "C765434256",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 2806.0,
    },
}


st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .hero {
            padding: 1.25rem 1.25rem 1rem 1.25rem;
            border-radius: 1rem;
            background: linear-gradient(135deg, rgba(14, 165, 233, 0.14), rgba(15, 23, 42, 0.04));
            border: 1px solid rgba(15, 23, 42, 0.08);
            margin-bottom: 1rem;
        }
        .small-note {
            color: #475569;
            font-size: 0.95rem;
        }
        .footer-credit {
            margin-top: 2rem;
            padding: 0.9rem 1rem;
            text-align: center;
            border-top: 1px solid rgba(15, 23, 42, 0.12);
            color: #334155;
            font-size: 0.95rem;
            font-weight: 600;
            letter-spacing: 0.2px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / "notebooks" / "credit_card_model.pkl"

    if model_path.exists():
        return joblib.load(model_path)

    raise FileNotFoundError(
        "Model file not found. Place credit_card_model.pkl in the notebooks folder.\n"
        f"Expected path:\n- {model_path}"
    )


def apply_sample_to_state(sample_name=None) -> None:
    if sample_name is None:
        sample_name = st.session_state.sample_selector

    sample = SAMPLE_TRANSACTIONS[sample_name]
    for field_name, value in sample.items():
        st.session_state[field_name] = value
    st.session_state.selected_sample = sample_name


def initialize_form_state() -> None:
    default_sample = "Manual Input"

    if st.session_state.get("selected_sample") not in SAMPLE_TRANSACTIONS:
        st.session_state.selected_sample = default_sample

    if not all(field in st.session_state for field in MODEL_INPUT_COLUMNS):
        apply_sample_to_state(st.session_state.selected_sample)


def predict_is_fraud(prediction_value) -> bool:
    normalized = str(prediction_value).strip().lower()
    return normalized in {"1", "true", "fraud", "fraudulent"}


def build_input_frame(form_values: dict) -> pd.DataFrame:
    return pd.DataFrame([form_values], columns=MODEL_INPUT_COLUMNS)


initialize_form_state()

try:
    model = load_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Please ensure the trained pipeline is saved in the notebooks directory before running the app.")
    st.stop()
except Exception as exc:
    st.error(f"Unexpected error while loading the model: {exc}")
    st.stop()


st.markdown(
    """
    <div class="hero">
        <h1 style="margin-bottom: 0.25rem;">🛡️ Credit Card Fraud Detection</h1>
        <p style="margin: 0; font-size: 1rem;">
            Enter transaction details or load a sample to check whether a payment looks normal or fraudulent.
        </p>
        <p class="small-note" style="margin-top: 0.5rem;">
            ඉක්මන් පරීක්ෂාව | Use the sample dropdown to auto-fill the form.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption("Model: Scikit-Learn Pipeline (Random Forest) • Accepted transaction types are restricted to the trained categories.")

if st.session_state.get("sample_selector") not in SAMPLE_TRANSACTIONS:
    st.session_state.sample_selector = next(iter(SAMPLE_TRANSACTIONS))

sample_name = st.selectbox(
    "Sample transaction / மாதிரி பரிவர்த்தனை",
    options=list(SAMPLE_TRANSACTIONS.keys()),
    key="sample_selector",
    on_change=apply_sample_to_state,
)

if st.session_state.selected_sample != sample_name:
    apply_sample_to_state(sample_name)

clear_clicked = st.button("Clear Form", help="Reset all fields to manual input defaults.")
if clear_clicked:
    st.session_state.sample_selector = "Manual Input"
    apply_sample_to_state("Manual Input")
    st.rerun()

st.subheader("Transaction Details | ගනුදෙනු විස්තර")

with st.form("prediction_form", clear_on_submit=False):
    left_col, right_col = st.columns(2)

    with left_col:
        step = st.number_input("Step", min_value=0, step=1, key="step")
        transaction_type = st.selectbox(
            "Type",
            TYPE_OPTIONS,
            key="type",
        )
        amount = st.number_input("Amount", min_value=0.0, step=1.0, format="%.2f", key="amount")
        oldbalance_org = st.number_input("Old Balance Org", min_value=0.0, step=1.0, format="%.2f", key="oldbalanceOrg")
        name_orig = st.text_input("Name Orig", key="nameOrig")

    with right_col:
        newbalance_orig = st.number_input("New Balance Org", min_value=0.0, step=1.0, format="%.2f", key="newbalanceOrig")
        name_dest = st.text_input("Name Dest", key="nameDest")
        oldbalance_dest = st.number_input("Old Balance Dest", min_value=0.0, step=1.0, format="%.2f", key="oldbalanceDest")
        newbalance_dest = st.number_input("New Balance Dest", min_value=0.0, step=1.0, format="%.2f", key="newbalanceDest")

    submitted = st.form_submit_button("Predict Now")


input_values = {
    "step": int(step),
    "type": transaction_type,
    "amount": float(amount),
    "nameOrig": name_orig,
    "oldbalanceOrg": float(oldbalance_org),
    "newbalanceOrig": float(newbalance_orig),
    "nameDest": name_dest,
    "oldbalanceDest": float(oldbalance_dest),
    "newbalanceDest": float(newbalance_dest),
}

input_df = build_input_frame(input_values)

with st.expander("Technical preview / තාක්ෂණික පෙරදසුන"):
    st.dataframe(input_df, use_container_width=True)


if submitted:
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    class_probabilities = dict(zip(model.classes_, probabilities))

    fraud_class = next(
        (
            class_label
            for class_label in model.classes_
            if str(class_label).strip().lower() in {"1", "true", "fraud", "fraudulent"}
        ),
        model.classes_[-1],
    )
    fraud_probability = float(class_probabilities.get(fraud_class, max(probabilities)))
    confidence_score = float(class_probabilities.get(prediction, max(probabilities)))
    is_fraud = predict_is_fraud(prediction)

    st.subheader("Prediction Result | ප්‍රතිඵලය")

    result_col, confidence_col = st.columns(2)
    with result_col:
        if is_fraud:
            st.error("🚨 Fraud Detected")
            st.write("This transaction was flagged as suspicious by the model.")
        else:
            st.success("✅ Normal Transaction")
            st.write("This transaction looks secure according to the model.")
            st.balloons()

    with confidence_col:
        st.metric("Confidence Score", f"{confidence_score:.2%}")
        st.metric("Fraud Probability", f"{fraud_probability:.2%}")

    if is_fraud:
        st.warning("Please review this payment before releasing funds.")
    else:
        st.info("No immediate risk signals were detected for this transaction.")


with st.sidebar:
    st.header("About")
    st.write("This app uses a saved Scikit-Learn Pipeline to classify payment transactions as normal or fraud.")
    st.write("Accepted types: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER")
    st.caption("සැලකිය යුතුයි: The form keeps the exact 9-column order expected by the model.")

st.markdown(
    '<div class="footer-credit">Developed by Kavindu Chamod</div>',
    unsafe_allow_html=True,
)