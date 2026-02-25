"""
==============================================================================
02_feature_engineering.py — ML Feature Pipeline for Hospitalization Prediction
==============================================================================

This script transforms the raw FAERS report data into a clean, ML-ready
feature matrix. It handles the unique challenges of pharmacovigilance data:
    - High missingness (FAERS data quality is highly variable)
    - Mixed data types (categorical + numeric)
    - Class imbalance (hospitalization is a subset of serious events)
    - Domain-specific feature engineering (polypharmacy, age groups)

Feature Categories:
    1. DEMOGRAPHIC — patient age (grouped), sex, weight
    2. DRUG — number of drugs, suspect/concomitant ratio, route, class
    3. REACTION — number of reactions, severity indicators
    4. REPORT — reporter type (HCP vs. consumer), country

Target Variable:
    seriousness_hospitalization (binary: 1 = hospitalized, 0 = not)

Output:
    - data/faers_features.csv        — full ML-ready feature matrix
    - data/feature_summary.csv       — feature statistics summary

Author: Sebastian Lijewski, PhD
==============================================================================
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# CONFIGURATION
# =============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "outputs")

# Age group boundaries (clinical convention)
AGE_BINS = [0, 2, 12, 18, 45, 65, 85, 150]
AGE_LABELS = [
    "neonate",       # 0–2
    "pediatric",     # 2–12
    "adolescent",    # 12–18
    "young_adult",   # 18–45
    "middle_aged",   # 45–65
    "elderly",       # 65–85
    "very_elderly",  # 85+
]

# Drug administration route mapping (openFDA codes → readable categories)
# Full list: https://open.fda.gov/fields/
ROUTE_MAP = {
    "048": "oral",
    "065": "oral",
    "040": "intravenous",
    "058": "subcutaneous",
    "041": "intramuscular",
    "054": "topical",
    "064": "rectal",
    "070": "transdermal",
    "062": "nasal",
    "061": "inhalation",
}

# Reporter qualification codes
REPORTER_MAP = {
    "1": "physician",
    "2": "pharmacist",
    "3": "other_hcp",
    "4": "lawyer",
    "5": "consumer",
}


# =============================================================================
# FEATURE ENGINEERING FUNCTIONS
# =============================================================================

def clean_demographics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and engineer demographic features.

    Handles:
    - Invalid ages (negative, >120)
    - Missing sex encoding (0 → NaN)
    - Weight outliers (< 2 kg or > 300 kg)
    - Age grouping (clinical convention)
    """
    # --- Age ---
    # Remove clearly erroneous ages
    df["patient_age"] = df["patient_age"].apply(
        lambda x: x if pd.notna(x) and 0 <= x <= 120 else np.nan
    )

    # Create age groups for ML (ordinal encoding more robust than raw age)
    df["age_group"] = pd.cut(
        df["patient_age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )

    # Impute missing age with median (common approach for FAERS)
    median_age = df["patient_age"].median()
    df["patient_age_imputed"] = df["patient_age"].fillna(median_age)

    # --- Sex ---
    # FAERS encoding: 0=unknown, 1=male, 2=female
    df["patient_sex"] = df["patient_sex"].replace({0: np.nan, "0": np.nan})
    df["patient_sex_cat"] = df["patient_sex"].map(
        {1: "male", 2: "female", "1": "male", "2": "female"}
    )

    # --- Weight ---
    df["patient_weight"] = df["patient_weight"].apply(
        lambda x: x if pd.notna(x) and 2 <= x <= 300 else np.nan
    )
    median_weight = df["patient_weight"].median()
    df["patient_weight_imputed"] = df["patient_weight"].fillna(
        median_weight if pd.notna(median_weight) else 70.0
    )

    return df


def engineer_drug_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer drug-related features.

    Key features:
    - Polypharmacy indicators (n_drugs_total, suspect ratio)
    - Route of administration (categorical)
    - Drug class (from collection metadata)
    """
    # --- Polypharmacy indicator ---
    # Polypharmacy (>5 drugs) is a key risk factor for hospitalization
    df["is_polypharmacy"] = (df["n_drugs_total"] >= 5).astype(int)

    # Ratio of suspect drugs to total drugs
    df["suspect_drug_ratio"] = np.where(
        df["n_drugs_total"] > 0,
        df["n_suspect_drugs"] / df["n_drugs_total"],
        0,
    )

    # --- Route ---
    df["drug_route_cat"] = df["drug_route"].astype(str).map(ROUTE_MAP)
    df["drug_route_cat"] = df["drug_route_cat"].fillna("other")

    return df


def engineer_reaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer reaction-related features.

    Features:
    - Number of reactions (severity proxy)
    - Whether any reaction had a fatal outcome
    - Multi-reaction indicator
    """
    # Multiple reactions suggest higher clinical complexity
    df["is_multi_reaction"] = (df["n_reactions"] > 1).astype(int)

    # Bucketed reaction count (to reduce noise from extreme values)
    df["reaction_count_bucket"] = pd.cut(
        df["n_reactions"],
        bins=[0, 1, 3, 5, 10, 100],
        labels=["1", "2-3", "4-5", "6-10", "10+"],
        right=True,
    )

    return df


def engineer_metadata_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer features from report metadata.

    Reporter qualification is important: physician reports are more likely
    to be for serious events, while consumer reports may lack clinical detail.
    """
    # Reporter type
    df["reporter_type"] = (
        df["reporter_qualification"].astype(str).map(REPORTER_MAP)
    )
    df["reporter_type"] = df["reporter_type"].fillna("consumer")

    # Binary: was it reported by a healthcare professional?
    df["is_hcp_reported"] = df["reporter_type"].isin(
        ["physician", "pharmacist", "other_hcp"]
    ).astype(int)

    return df


def create_final_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select and encode final features for ML.

    Performs:
    - One-hot encoding of categorical features
    - Feature selection (drop leaky/redundant columns)
    - Final column ordering
    """
    # ---- Select features ----
    # IMPORTANT: We must NOT include seriousness_death or other seriousness
    # sub-flags as features, because they are co-determined with
    # seriousness_hospitalization. Including them would cause data leakage.
    # We DO include is_serious only if needed, but since hospitalization
    # implies seriousness, this would also be leaky. Instead, we use
    # clinical and reporting features only.

    numeric_features = [
        "patient_age_imputed",
        "patient_weight_imputed",
        "n_reactions",
        "n_drugs_total",
        "n_suspect_drugs",
        "n_concomitant_drugs",
        "n_interacting_drugs",
        "suspect_drug_ratio",
        "is_polypharmacy",
        "is_multi_reaction",
        "has_fatal_outcome",
        "is_hcp_reported",
    ]

    categorical_features = [
        "patient_sex_cat",
        "age_group",
        "drug_route_cat",
        "drug_class",
        "reporter_type",
        "reaction_count_bucket",
    ]

    target = "seriousness_hospitalization"

    # One-hot encode categoricals
    df_features = df[numeric_features + categorical_features + [target]].copy()
    df_encoded = pd.get_dummies(
        df_features,
        columns=categorical_features,
        drop_first=False,  # Keep all for interpretability
        dtype=int,
    )

    # Drop rows where target is missing
    df_encoded = df_encoded.dropna(subset=[target])

    # Fill remaining NaN in numeric features with 0
    df_encoded = df_encoded.fillna(0)

    return df_encoded


# =============================================================================
# REPORTING
# =============================================================================

def generate_feature_report(df_raw: pd.DataFrame, df_final: pd.DataFrame):
    """
    Generate and save a summary of the feature engineering process.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    summary = {
        "metric": [
            "Total raw records",
            "Total records after cleaning",
            "Number of features",
            "Hospitalization rate",
            "Mean patient age",
            "Female ratio",
            "Mean drugs per report",
            "Mean reactions per report",
            "Polypharmacy rate",
            "HCP reporter rate",
        ],
        "value": [
            len(df_raw),
            len(df_final),
            len(df_final.columns) - 1,
            df_final["seriousness_hospitalization"].mean(),
            df_raw["patient_age"].mean(),
            (df_raw["patient_sex"].astype(str) == "2").mean(),
            df_raw["n_drugs_total"].mean(),
            df_raw["n_reactions"].mean(),
            (df_raw["n_drugs_total"] >= 5).mean(),
            df_raw["reporter_qualification"].astype(str).isin(
                ["1", "2", "3"]
            ).mean(),
        ],
    }

    df_summary = pd.DataFrame(summary)
    df_summary.to_csv(
        os.path.join(OUTPUT_DIR, "feature_summary.csv"), index=False
    )

    # Print summary
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 60)
    for _, row in df_summary.iterrows():
        val = row["value"]
        if isinstance(val, float) and val < 1:
            print(f"  {row['metric']:.<40} {val:.1%}")
        elif isinstance(val, float):
            print(f"  {row['metric']:.<40} {val:,.1f}")
        else:
            print(f"  {row['metric']:.<40} {val:,}")

    # Class distribution chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Target distribution
    target_counts = df_final["seriousness_hospitalization"].value_counts()
    axes[0].bar(
        ["Not Hospitalized", "Hospitalized"],
        [target_counts.get(0, 0), target_counts.get(1, 0)],
        color=["#457B9D", "#E63946"],
        edgecolor="white",
    )
    axes[0].set_title("Target Variable Distribution", fontweight="bold")
    axes[0].set_ylabel("Number of Reports")

    for i, (label, count) in enumerate(
        zip(["Not Hospitalized", "Hospitalized"],
            [target_counts.get(0, 0), target_counts.get(1, 0)])
    ):
        axes[0].text(i, count + 100, f"{count:,}", ha="center", fontweight="bold")

    # Drug class distribution
    class_counts = df_raw["drug_class"].value_counts()
    axes[1].barh(class_counts.index, class_counts.values,
                 color="#2A9D8F", edgecolor="white")
    axes[1].set_title("Reports by Drug Class", fontweight="bold")
    axes[1].set_xlabel("Number of Reports")

    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "00_data_distribution.png"),
        dpi=150, bbox_inches="tight",
    )
    plt.close()
    print(f"\n  ✓ Saved: outputs/00_data_distribution.png")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Execute the feature engineering pipeline."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("FEATURE ENGINEERING PIPELINE")
    print("=" * 60)

    # Load raw data
    raw_path = os.path.join(DATA_DIR, "faers_reports_raw.csv")
    df = pd.read_csv(raw_path)
    print(f"\nLoaded {len(df):,} raw reports from {raw_path}")

    # Apply feature engineering steps
    print("\nStep 1: Cleaning demographics...")
    df = clean_demographics(df)

    print("Step 2: Engineering drug features...")
    df = engineer_drug_features(df)

    print("Step 3: Engineering reaction features...")
    df = engineer_reaction_features(df)

    print("Step 4: Engineering metadata features...")
    df = engineer_metadata_features(df)

    print("Step 5: Creating final feature matrix...")
    df_final = create_final_feature_matrix(df)

    # Save
    output_path = os.path.join(DATA_DIR, "faers_features.csv")
    df_final.to_csv(output_path, index=False)
    print(f"\n✓ Saved ML-ready features: {output_path}")
    print(f"  Shape: {df_final.shape[0]:,} rows × {df_final.shape[1]} columns")

    # Report
    generate_feature_report(df, df_final)


if __name__ == "__main__":
    main()
