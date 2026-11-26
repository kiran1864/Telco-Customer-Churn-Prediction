import glob
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📉", layout="wide")

# --------------------------------------------------------------------------
# Load model: upload the model.pkl you downloaded from MLflow (sidebar), or place
# any .pkl / .joblib pipeline file in this folder
# --------------------------------------------------------------------------

def find_model_files():
    patterns = [
        "best_model_*.joblib", "models/*.joblib", "*.joblib",
        "models/*.pkl", "*.pkl",
    ]
    found = []
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            if f not in found:
                found.append(f)
    return found


MODEL_FILES = find_model_files()


@st.cache_resource
def load_model(path):
    return joblib.load(path)


st.title("📉 Telco Customer Churn Predictor")

pipeline = None

with st.sidebar:
    st.header("Model")
    uploaded = st.file_uploader("Upload a model (.joblib / .pkl)", type=["joblib", "pkl"])
    if uploaded is not None:
        pipeline = joblib.load(uploaded)
        st.caption(f"Using uploaded file: {uploaded.name}")
    elif MODEL_FILES:
        model_path = st.selectbox("Model file", MODEL_FILES)
        pipeline = load_model(model_path)

if pipeline is None:
    st.error(
        "No model loaded. Download your chosen model from MLflow "
        "(run -> Artifacts -> `model.pkl`) and upload it using the sidebar, "
        "or place the file in this folder and reload the page."
    )
    st.caption(f"App is looking in: `{os.getcwd()}`")
    st.stop()

# The saved object should be the full sklearn Pipeline (preprocessing + model)
estimator = pipeline.steps[-1][1] if hasattr(pipeline, "steps") else pipeline

with st.sidebar:
    st.write(f"**Algorithm:** {estimator.__class__.__name__}")
    st.caption("app.py version: v4 (pandas-3 fix)")

    has_proba = hasattr(estimator, "predict_proba")
    if has_proba:
        threshold = st.slider(
            "Churn threshold", 0.05, 0.95, 0.50, 0.05,
            help="Predict churn when probability is at or above this value. "
                 "Lower it to catch more churners (higher recall).",
        )
    else:
        threshold = 0.0
        st.caption("This model has no probabilities; using decision score > 0.")

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]


def adapt_input(df):
    """Match the input to what the loaded pipeline was trained on.

    Older models were trained with SeniorCitizen as a 0/1 number, newer ones with
    "No"/"Yes" text. Check which one this pipeline expects and convert.
    """
    from sklearn.compose import ColumnTransformer

    df = df.copy()
    numeric_cols = []
    for _, step in getattr(pipeline, "steps", []):
        if isinstance(step, ColumnTransformer):
            for name, _, cols in step.transformers_:
                if name == "num":
                    numeric_cols = list(cols)

    # pandas 3 uses a dedicated string dtype (not `object`), so test for "not numeric"
    if "SeniorCitizen" in numeric_cols and not pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = (
            df["SeniorCitizen"].astype(str).map({"No": 0, "Yes": 1, "0": 0, "1": 1}).astype(float)
        )
    return df


def score(df):
    """Return (churn_score, churn_flag). Score is a probability when available."""
    df = adapt_input(df)
    try:
        if has_proba:
            s = pipeline.predict_proba(df)[:, 1]
            return s, (s >= threshold).astype(int)
        s = pipeline.decision_function(df)
        return s, (s > 0).astype(int)
    except Exception as e:
        st.error(
            "This model file can't score the raw Telco columns. It must be the full "
            "pipeline (preprocessing + model) saved by the training script, not a bare "
            f"model trained on already-encoded data.\n\nDetails: `{e}`"
        )
        st.stop()


def clean_batch(df):
    """Apply the same cleaning used in training."""
    df = df.copy()
    df = df.drop(columns=[c for c in ["customerID", "Churn"] if c in df.columns])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df[FEATURE_COLUMNS]


tab_single, tab_batch = st.tabs(["Single customer", "Batch (CSV)"])

# --------------------------------------------------------------------------
# Single customer
# --------------------------------------------------------------------------

with tab_single:
    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Demographics")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with c2:
        st.subheader("Services")
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multi = st.selectbox(
            "Multiple lines",
            ["No phone service", "No", "Yes"] if phone == "No" else ["No", "Yes"],
        )
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        addon_opts = ["No internet service"] if internet == "No" else ["No", "Yes"]
        online_sec = st.selectbox("Online security", addon_opts)
        online_bak = st.selectbox("Online backup", addon_opts)
        device = st.selectbox("Device protection", addon_opts)
        tech = st.selectbox("Tech support", addon_opts)
        tv = st.selectbox("Streaming TV", addon_opts)
        movies = st.selectbox("Streaming movies", addon_opts)

    with c3:
        st.subheader("Account")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 70.0, 0.05)
        total = st.number_input(
            "Total charges ($)", 0.0, 10000.0, float(round(monthly * tenure, 2)), 0.05
        )

    if st.button("Predict churn", type="primary"):
        row = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multi,
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "OnlineBackup": online_bak,
            "DeviceProtection": device,
            "TechSupport": tech,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }])[FEATURE_COLUMNS]

        s, flag = score(row)

        st.divider()
        if flag[0] == 1:
            st.error("⚠️ This customer is likely to **churn**.")
        else:
            st.success("✅ This customer is likely to **stay**.")

        if has_proba:
            st.metric("Churn probability", f"{s[0]:.1%}")
            st.progress(float(np.clip(s[0], 0, 1)))
        else:
            st.metric("Decision score", f"{s[0]:.3f}")

# --------------------------------------------------------------------------
# Batch prediction
# --------------------------------------------------------------------------

with tab_batch:
    st.write(
        "Upload a CSV with the same columns as the Telco dataset "
        "(`customerID` and `Churn` are optional and ignored)."
    )
    file = st.file_uploader("CSV file", type="csv")

    if file is not None:
        raw = pd.read_csv(file)
        missing = [c for c in FEATURE_COLUMNS if c not in raw.columns]

        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            X_new = clean_batch(raw)
            s, flag = score(X_new)

            out = raw.copy()
            out["churn_score" if not has_proba else "churn_probability"] = s
            out["predicted_churn"] = np.where(flag == 1, "Yes", "No")

            m1, m2 = st.columns(2)
            m1.metric("Customers", len(out))
            m2.metric("Predicted to churn", f"{flag.mean():.1%}")

            st.dataframe(out, use_container_width=True)
            st.download_button(
                "Download predictions",
                out.to_csv(index=False).encode("utf-8"),
                file_name="churn_predictions.csv",
                mime="text/csv",
            )