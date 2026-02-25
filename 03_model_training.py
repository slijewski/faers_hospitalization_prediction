"""
ML model training for FDA FAERS hospitalization prediction.
Trains Logistic Regression, RF, and XGBoost with SMOTE.
"""

import os
import json
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score,
    classification_report, confusion_matrix, f1_score, accuracy_score,
)

from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

import shap

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Config

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
MODEL_DIR = os.path.join(SCRIPT_DIR, "models")

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "seriousness_hospitalization"

# Visual style
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_context("talk", font_scale=0.85)


# Model definitions

def get_models() -> dict:
    """
    Define the model zoo.

    Each model is configured to handle class imbalance either through
    built-in class_weight or via SMOTE preprocessing.
    """
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",  # Auto-adjusts for imbalance
            max_iter=1000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            max_depth=15,
            min_samples_split=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            # scale_pos_weight will be set dynamically based on class ratio
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            use_label_encoder=False,
        ),
    }


# =============================================================================
# TRAINING AND EVALUATION
# =============================================================================

def prepare_data(df: pd.DataFrame):
    """
    Prepare train/test splits with optional SMOTE oversampling.

    Returns
    -------
    tuple of (X_train, X_test, y_train, y_test, feature_names, scaler)
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    feature_names = X.columns.tolist()

    # Stratified split preserves class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print(f"  Train set: {len(X_train):,} ({y_train.mean():.1%} positive)")
    print(f"  Test set:  {len(X_test):,} ({y_test.mean():.1%} positive)")

    # Standardize numeric features (important for Logistic Regression)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=feature_names,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_names,
        index=X_test.index,
    )

    # Apply SMOTE to training set only (never to test set!)
    try:
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train_resampled, y_train_resampled = smote.fit_resample(
            X_train_scaled, y_train
        )
        print(f"  After SMOTE: {len(X_train_resampled):,} "
              f"({y_train_resampled.mean():.1%} positive)")
    except ValueError:
        # SMOTE may fail if too few samples in minority class
        print("  ⚠ SMOTE failed (insufficient minority samples). "
              "Using original data.")
        X_train_resampled = X_train_scaled
        y_train_resampled = y_train

    return (X_train_resampled, X_test_scaled, y_train_resampled, y_test,
            feature_names, scaler, X_train_scaled)


def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    """
    Train all models and collect evaluation metrics.

    Returns
    -------
    dict : model_name → {model, metrics, y_pred, y_proba}
    """
    models = get_models()

    # Set XGBoost scale_pos_weight dynamically
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    if n_pos > 0:
        models["XGBoost"].set_params(scale_pos_weight=n_neg / n_pos)

    results = {}

    for name, model in models.items():
        print(f"\n  Training {name}...")

        # Train
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        # Evaluate
        auc_roc = roc_auc_score(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        f1 = f1_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)

        # Cross-validation (on training set, 5-fold)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="roc_auc"
        )

        metrics = {
            "AUC-ROC": auc_roc,
            "Average Precision": ap,
            "F1 Score": f1,
            "Accuracy": acc,
            "CV AUC-ROC (mean)": cv_scores.mean(),
            "CV AUC-ROC (std)": cv_scores.std(),
        }

        results[name] = {
            "model": model,
            "metrics": metrics,
            "y_pred": y_pred,
            "y_proba": y_proba,
        }

        print(f"    AUC-ROC:  {auc_roc:.4f}")
        print(f"    AP:       {ap:.4f}")
        print(f"    F1:       {f1:.4f}")
        print(f"    CV AUC:   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return results


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def plot_roc_curves(results: dict, y_test):
    """Plot ROC curves for all models on one chart."""
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = ["#E63946", "#457B9D", "#2A9D8F"]

    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        auc = res["metrics"]["AUC-ROC"]
        ax.plot(fpr, tpr, color=color, linewidth=2.5,
                label=f"{name} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Hospitalization Prediction",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_roc_curves.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: 01_roc_curves.png")


def plot_precision_recall(results: dict, y_test):
    """Plot Precision–Recall curves (important for imbalanced datasets)."""
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = ["#E63946", "#457B9D", "#2A9D8F"]

    for (name, res), color in zip(results.items(), colors):
        precision, recall, _ = precision_recall_curve(y_test, res["y_proba"])
        ap = res["metrics"]["Average Precision"]
        ax.plot(recall, precision, color=color, linewidth=2.5,
                label=f"{name} (AP = {ap:.3f})")

    # Baseline: fraction of positives
    baseline = y_test.mean()
    ax.axhline(y=baseline, color="gray", linestyle="--", linewidth=1,
               label=f"Baseline ({baseline:.3f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision–Recall Curves — Hospitalization Prediction",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_precision_recall.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: 02_precision_recall.png")


def plot_confusion_matrix(y_test, y_pred, model_name: str):
    """Plot confusion matrix for the best model."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))

    sns.heatmap(
        cm, annot=True, fmt=",d", cmap="Blues",
        xticklabels=["Not Hospitalized", "Hospitalized"],
        yticklabels=["Not Hospitalized", "Hospitalized"],
        ax=ax, annot_kws={"fontsize": 16},
        linewidths=1, linecolor="white",
    )

    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}",
                 fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_confusion_matrix.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: 03_confusion_matrix.png")


def plot_feature_importance(model, feature_names: list, top_n: int = 20):
    """Plot feature importance from the XGBoost model."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(
        range(len(indices)),
        importances[indices],
        color="#2A9D8F",
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices], fontsize=9)
    ax.set_xlabel("Feature Importance (Gain)", fontsize=12)
    ax.set_title(f"Top {top_n} Feature Importances — XGBoost",
                 fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_feature_importance.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: 04_feature_importance.png")


def plot_shap(model, X_test, feature_names: list, max_display: int = 20):
    """
    Generate SHAP summary plot for the best model.

    SHAP (SHapley Additive exPlanations) provides theoretically-grounded
    feature attributions. Each dot represents one prediction, showing how
    each feature pushes the prediction higher (right) or lower (left).
    """
    print("\n  Computing SHAP values (this may take a moment)...")

    # Use a subsample for performance
    sample_size = min(1000, len(X_test))
    X_sample = X_test.iloc[:sample_size]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    fig, ax = plt.subplots(figsize=(12, 10))
    shap.summary_plot(
        shap_values, X_sample,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
        plot_size=(12, 10),
    )

    plt.title("SHAP Feature Impact — Hospitalization Prediction",
              fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_shap_summary.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: 05_shap_summary.png")


# =============================================================================
# MODEL SAVING
# =============================================================================

def save_best_model(results: dict, scaler, feature_names: list):
    """
    Save the best performing model, scaler, and feature metadata.

    We select the best model based on AUC-ROC, as it is the most
    appropriate metric for imbalanced classification.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Find best model by AUC-ROC
    best_name = max(results.keys(),
                    key=lambda k: results[k]["metrics"]["AUC-ROC"])
    best_model = results[best_name]["model"]
    best_auc = results[best_name]["metrics"]["AUC-ROC"]

    # Save model
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    joblib.dump(best_model, model_path)
    print(f"\n  ✓ Best model ({best_name}) saved: {model_path}")
    print(f"    AUC-ROC: {best_auc:.4f}")

    # Save scaler
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"  ✓ Scaler saved: {scaler_path}")

    # Save feature names (needed for inference in the Streamlit app)
    features_path = os.path.join(MODEL_DIR, "feature_names.json")
    with open(features_path, "w") as f:
        json.dump(feature_names, f,  indent=2)
    print(f"  ✓ Feature names saved: {features_path}")

    # Save metrics summary
    metrics_rows = []
    for name, res in results.items():
        row = {"Model": name, **res["metrics"]}
        metrics_rows.append(row)
    df_metrics = pd.DataFrame(metrics_rows)
    df_metrics.to_csv(
        os.path.join(OUTPUT_DIR, "model_metrics.csv"), index=False
    )
    print(f"  ✓ Metrics saved: outputs/model_metrics.csv")

    return best_name, best_model


# =============================================================================
# MAIN
# =============================================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("MODEL TRAINING — Hospitalization Prediction")
    print("=" * 60)

    # Load feature matrix
    df = pd.read_csv(os.path.join(DATA_DIR, "faers_features.csv"))
    print(f"\nLoaded feature matrix: {df.shape[0]:,} × {df.shape[1]}")

    # Prepare data
    print("\nPreparing train/test splits...")
    (X_train, X_test, y_train, y_test,
     feature_names, scaler, X_train_orig) = prepare_data(df)

    # Train and evaluate
    print("\n" + "=" * 60)
    print("TRAINING MODELS")
    print("=" * 60)
    results = train_and_evaluate(X_train, X_test, y_train, y_test,
                                 feature_names)

    # Visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    plot_roc_curves(results, y_test)
    plot_precision_recall(results, y_test)

    # Best model analysis
    best_name, best_model = save_best_model(results, scaler, feature_names)
    best_res = results[best_name]

    plot_confusion_matrix(y_test, best_res["y_pred"], best_name)

    if hasattr(best_model, "feature_importances_"):
        plot_feature_importance(best_model, feature_names)
        plot_shap(best_model, X_test, feature_names)

    # Classification report
    print("\n" + "=" * 60)
    print(f"CLASSIFICATION REPORT — {best_name}")
    print("=" * 60)
    print(classification_report(
        y_test, best_res["y_pred"],
        target_names=["Not Hospitalized", "Hospitalized"],
    ))


if __name__ == "__main__":
    main()
