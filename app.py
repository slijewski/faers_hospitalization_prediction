"""
FAERS Hospitalization Risk Prediction Dashboard.
"""

import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib

# Page config

st.set_page_config(
    page_title="Hospitalization Risk Predictor — FAERS",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paths

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, "models")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
DATA_DIR = os.path.join(SCRIPT_DIR, "data")


@st.cache_resource
def load_model():
    """Load the trained model, scaler, and feature names."""
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    features_path = os.path.join(MODEL_DIR, "feature_names.json")

    if not all(os.path.exists(p) for p in [model_path, scaler_path, features_path]):
        return None, None, None

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    with open(features_path, "r") as f:
        feature_names = json.load(f)

    return model, scaler, feature_names


@st.cache_data
def load_metrics():
    """Load model performance metrics."""
    path = os.path.join(OUTPUT_DIR, "model_metrics.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


# =============================================================================
# SIDEBAR
# =============================================================================

def render_sidebar():
    st.sidebar.title("🏥 FAERS Risk Predictor")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        ["🏠 Overview", "🔮 Predict Risk", "📊 Model Performance"],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Data:** [openFDA](https://open.fda.gov/)\n\n"
        "**Model:** XGBoost + SHAP\n\n"
        "**Author:** Sebastian Lijewski, PhD"
    )
    st.sidebar.markdown("---")
    st.sidebar.warning(
        "⚠️ **Disclaimer:** Educational tool only. "
        "Not for clinical decision-making."
    )

    return page


# =============================================================================
# PAGE: OVERVIEW
# =============================================================================

def page_overview():
    st.title("🏥 Adverse Event Hospitalization Risk Predictor")
    st.markdown("### Predicting Outcomes from FDA FAERS Reports Using Machine Learning")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    metrics = load_metrics()
    if metrics is not None and len(metrics) > 0:
        best = metrics.loc[metrics["AUC-ROC"].idxmax()]
        col1.metric("Best Model", best["Model"])
        col2.metric("AUC-ROC", f"{best['AUC-ROC']:.3f}")
        col3.metric("F1 Score", f"{best['F1 Score']:.3f}")
        col4.metric("Drug Classes", "4")
    else:
        col1.metric("Model", "XGBoost")
        col2.metric("Drug Classes", "4")
        col3.metric("Features", "20+")
        col4.metric("Method", "SHAP + SMOTE")

    st.markdown("---")

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown(
            """
            ## Research Question

            > **Can we predict which FDA adverse event reports will result
            > in hospitalization based on patient demographics, drug
            > characteristics, and report metadata?**

            ## Approach

            This project trains ML models on real FDA FAERS data to predict
            hospitalization outcomes. The key challenge is **class imbalance**
            — most adverse events don't result in hospitalization.

            ### Pipeline:
            1. **Data Collection** — ~20,000 individual reports from openFDA
               across 4 drug classes (26 drugs)
            2. **Feature Engineering** — 20+ features capturing patient
               demographics, polypharmacy, reaction severity, and metadata
            3. **Model Training** — Logistic Regression, Random Forest,
               XGBoost with SMOTE + class weighting
            4. **Explainability** — SHAP values for individual predictions
            """
        )

    with col_right:
        st.markdown(
            """
            ## Feature Categories

            | Category | Features |
            |---|---|
            | **Demographics** | Age, Sex, Weight |
            | **Drug** | N drugs, polypharmacy, route, class |
            | **Reactions** | N reactions, fatal outcome |
            | **Report** | Reporter type, HCP flag |

            ## Drug Classes

            - 💊 Antidepressants (8 drugs)
            - 💉 Antihypertensives (6 drugs)
            - 💊 Analgesics (6 drugs)
            - 💊 Antibiotics (6 drugs)
            """
        )


# =============================================================================
# PAGE: PREDICT
# =============================================================================

def page_predict():
    st.title("🔮 Individual Risk Prediction")

    model, scaler, feature_names = load_model()

    if model is None:
        st.error(
            "⚠️ Model not found. Run `python 03_model_training.py` first."
        )
        return

    st.markdown("Enter patient and drug parameters to predict hospitalization risk.")
    st.markdown("---")

    # --- Input Form ---
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 👤 Patient Demographics")
        age = st.slider("Patient Age (years)", 0, 100, 55)
        sex = st.selectbox("Sex", ["Male", "Female"])
        weight = st.slider("Weight (kg)", 30, 150, 70)

    with col2:
        st.markdown("### 💊 Drug Information")
        n_drugs = st.slider("Total Drugs", 1, 20, 3)
        n_suspect = st.slider("Suspect Drugs", 1, min(n_drugs, 10), 1)
        drug_class = st.selectbox(
            "Drug Class",
            ["Antidepressants", "Antihypertensives", "Analgesics", "Antibiotics"],
        )
        route = st.selectbox(
            "Route of Administration",
            ["oral", "intravenous", "subcutaneous", "intramuscular",
             "topical", "other"],
        )
        is_polypharmacy = 1 if n_drugs >= 5 else 0

    with col3:
        st.markdown("### ⚕️ Adverse Event Details")
        n_reactions = st.slider("Number of Reactions", 1, 20, 3)
        has_fatal = st.selectbox("Fatal Outcome Reported?", ["No", "Yes"])
        reporter = st.selectbox(
            "Reporter Type",
            ["physician", "pharmacist", "other_hcp", "consumer", "lawyer"],
        )

    st.markdown("---")

    # --- Build feature vector ---
    if st.button("🔮 Predict Hospitalization Risk", type="primary",
                 use_container_width=True):

        # Construct feature dictionary matching training features
        input_features = {
            "patient_age_imputed": age,
            "patient_weight_imputed": weight,
            "n_reactions": n_reactions,
            "n_drugs_total": n_drugs,
            "n_suspect_drugs": n_suspect,
            "n_concomitant_drugs": max(0, n_drugs - n_suspect),
            "n_interacting_drugs": 0,
            "suspect_drug_ratio": n_suspect / max(n_drugs, 1),
            "is_polypharmacy": is_polypharmacy,
            "is_multi_reaction": 1 if n_reactions > 1 else 0,
            "has_fatal_outcome": 1 if has_fatal == "Yes" else 0,
            "is_hcp_reported": 1 if reporter in [
                "physician", "pharmacist", "other_hcp"
            ] else 0,
        }

        # Create DataFrame with all feature names (initialized to 0)
        input_df = pd.DataFrame([{feat: 0 for feat in feature_names}])

        # Fill in the known numeric features
        for key, value in input_features.items():
            if key in input_df.columns:
                input_df[key] = value

        # Set one-hot encoded values
        sex_col = f"patient_sex_cat_{sex.lower()}"
        if sex_col in input_df.columns:
            input_df[sex_col] = 1

        route_col = f"drug_route_cat_{route}"
        if route_col in input_df.columns:
            input_df[route_col] = 1

        class_col = f"drug_class_{drug_class}"
        if class_col in input_df.columns:
            input_df[class_col] = 1

        reporter_col = f"reporter_type_{reporter}"
        if reporter_col in input_df.columns:
            input_df[reporter_col] = 1

        # Age group
        if age < 2:
            ag = "neonate"
        elif age < 12:
            ag = "pediatric"
        elif age < 18:
            ag = "adolescent"
        elif age < 45:
            ag = "young_adult"
        elif age < 65:
            ag = "middle_aged"
        elif age < 85:
            ag = "elderly"
        else:
            ag = "very_elderly"
        ag_col = f"age_group_{ag}"
        if ag_col in input_df.columns:
            input_df[ag_col] = 1

        # Reaction bucket
        if n_reactions <= 1:
            rb = "1"
        elif n_reactions <= 3:
            rb = "2-3"
        elif n_reactions <= 5:
            rb = "4-5"
        elif n_reactions <= 10:
            rb = "6-10"
        else:
            rb = "10+"
        rb_col = f"reaction_count_bucket_{rb}"
        if rb_col in input_df.columns:
            input_df[rb_col] = 1

        # Scale features
        input_scaled = scaler.transform(input_df)

        # Predict
        probability = model.predict_proba(input_scaled)[0][1]

        # --- Display results ---
        st.markdown("---")
        st.markdown("## Prediction Result")

        col_gauge, col_details = st.columns([2, 1])

        with col_gauge:
            # Risk gauge
            risk_color = (
                "#2A9D8F" if probability < 0.3 else
                "#E9C46A" if probability < 0.6 else
                "#E63946"
            )
            risk_label = (
                "LOW RISK" if probability < 0.3 else
                "MODERATE RISK" if probability < 0.6 else
                "HIGH RISK"
            )

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                number={"suffix": "%", "font": {"size": 48}},
                title={"text": f"Hospitalization Risk — {risk_label}",
                       "font": {"size": 18}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": risk_color},
                    "steps": [
                        {"range": [0, 30], "color": "#D9F2EE"},
                        {"range": [30, 60], "color": "#FFF3CD"},
                        {"range": [60, 100], "color": "#FECDD3"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": 50,
                    },
                },
            ))
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        with col_details:
            st.markdown("### Input Summary")
            st.markdown(f"- **Age:** {age} years ({ag})")
            st.markdown(f"- **Sex:** {sex}")
            st.markdown(f"- **Weight:** {weight} kg")
            st.markdown(f"- **Total drugs:** {n_drugs} "
                        f"({'polypharmacy' if is_polypharmacy else 'no polypharmacy'})")
            st.markdown(f"- **Drug class:** {drug_class}")
            st.markdown(f"- **Route:** {route}")
            st.markdown(f"- **Reactions:** {n_reactions}")
            st.markdown(f"- **Reporter:** {reporter}")

        # SHAP explanation
        try:
            import shap
            st.markdown("---")
            st.markdown("### 🔍 SHAP Explanation (Why this prediction?)")

            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(input_scaled)

            # Get top contributing features
            shap_df = pd.DataFrame({
                "Feature": feature_names,
                "SHAP Value": shap_values[0],
                "Abs SHAP": np.abs(shap_values[0]),
            }).nlargest(10, "Abs SHAP")

            fig_shap = go.Figure()
            colors = ["#E63946" if v > 0 else "#457B9D"
                      for v in shap_df["SHAP Value"]]

            fig_shap.add_trace(go.Bar(
                x=shap_df["SHAP Value"],
                y=shap_df["Feature"],
                orientation="h",
                marker_color=colors,
            ))
            fig_shap.update_layout(
                title="Top 10 Features Influencing This Prediction",
                xaxis_title="SHAP Value (→ increases risk | ← decreases risk)",
                height=400,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_shap, use_container_width=True)

            st.caption(
                "Red bars push the prediction toward hospitalization. "
                "Blue bars push away from hospitalization."
            )
        except Exception as e:
            st.info(f"SHAP explanation unavailable: {e}")


# =============================================================================
# PAGE: MODEL PERFORMANCE
# =============================================================================

def page_performance():
    st.title("📊 Model Performance Comparison")

    metrics = load_metrics()

    if metrics is None:
        st.error("⚠️ No metrics found. Run 03_model_training.py first.")
        return

    # --- Metrics table ---
    st.markdown("### Model Comparison")

    styled = metrics.style.format({
        "AUC-ROC": "{:.4f}",
        "Average Precision": "{:.4f}",
        "F1 Score": "{:.4f}",
        "Accuracy": "{:.4f}",
        "CV AUC-ROC (mean)": "{:.4f}",
        "CV AUC-ROC (std)": "{:.4f}",
    }).highlight_max(
        subset=["AUC-ROC", "Average Precision", "F1 Score"],
        color="#D9F2EE",
    )

    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.markdown("---")

    # --- Display saved plots ---
    col1, col2 = st.columns(2)

    roc_path = os.path.join(OUTPUT_DIR, "01_roc_curves.png")
    pr_path = os.path.join(OUTPUT_DIR, "02_precision_recall.png")
    cm_path = os.path.join(OUTPUT_DIR, "03_confusion_matrix.png")
    fi_path = os.path.join(OUTPUT_DIR, "04_feature_importance.png")
    shap_path = os.path.join(OUTPUT_DIR, "05_shap_summary.png")

    if os.path.exists(roc_path):
        with col1:
            st.markdown("### ROC Curves")
            st.image(roc_path)

    if os.path.exists(pr_path):
        with col2:
            st.markdown("### Precision–Recall Curves")
            st.image(pr_path)

    col3, col4 = st.columns(2)

    if os.path.exists(cm_path):
        with col3:
            st.markdown("### Confusion Matrix (Best Model)")
            st.image(cm_path)

    if os.path.exists(fi_path):
        with col4:
            st.markdown("### Feature Importance")
            st.image(fi_path)

    if os.path.exists(shap_path):
        st.markdown("### SHAP Summary Plot")
        st.image(shap_path)


# =============================================================================
# MAIN
# =============================================================================

def main():
    page = render_sidebar()

    if page == "🏠 Overview":
        page_overview()
    elif page == "🔮 Predict Risk":
        page_predict()
    elif page == "📊 Model Performance":
        page_performance()


if __name__ == "__main__":
    main()
