"""
==============================================================================
01_data_collection.py — FAERS Individual Report Collection for ML
==============================================================================

This script collects individual adverse event reports from the openFDA API
to build a dataset for predicting hospitalization outcomes.

Strategy:
    Unlike Project 1 (which used aggregated counts), this project requires
    individual report-level data with structured fields for feature engineering.

    We query reports from multiple therapeutic categories to ensure diversity:
    - Antidepressants (SSRIs, SNRIs)
    - Antihypertensives (ACE inhibitors, ARBs)
    - Analgesics (NSAIDs, opioids)
    - Antibiotics (fluoroquinolones, penicillins)

    The openFDA API returns max 1000 results per request, so we paginate
    using the 'skip' parameter to collect a target of ~5000 reports per
    drug class (~20,000+ total).

Extracted Fields (per report):
    - Patient demographics: sex, age, weight
    - Drug information: characterization, route, indication
    - Seriousness flags: hospitalization (TARGET), death, life-threatening
    - Reaction details: number of reactions, reaction terms
    - Report metadata: reporter qualification, country

Output:
    - data/faers_reports_raw.csv

Author: Sebastian Lijewski, PhD
==============================================================================
"""

import os
import time
import json
import requests
import pandas as pd
import numpy as np

# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_URL = "https://api.fda.gov/drug/event.json"

# Drug classes with representative generic names
# We sample from diverse therapeutic areas to create a heterogeneous dataset
DRUG_QUERIES = {
    "Antidepressants": [
        "fluoxetine", "sertraline", "paroxetine", "venlafaxine",
        "duloxetine", "escitalopram", "citalopram", "bupropion",
    ],
    "Antihypertensives": [
        "lisinopril", "losartan", "amlodipine", "metoprolol",
        "atenolol", "valsartan",
    ],
    "Analgesics": [
        "ibuprofen", "naproxen", "acetaminophen", "tramadol",
        "oxycodone", "celecoxib",
    ],
    "Antibiotics": [
        "amoxicillin", "azithromycin", "ciprofloxacin",
        "levofloxacin", "doxycycline", "metronidazole",
    ],
}

# Target number of reports per drug (limited by API pagination constraints)
REPORTS_PER_DRUG = 800

# API rate limiting
REQUEST_DELAY = 0.4
MAX_PER_REQUEST = 100  # Keep smaller for reliability

# Output
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")


# =============================================================================
# API FUNCTIONS
# =============================================================================

def query_openfda(params: dict, max_retries: int = 3) -> dict:
    """
    Execute a query with retry logic and exponential backoff.

    Parameters
    ----------
    params : dict
        API query parameters.
    max_retries : int
        Maximum retry attempts.

    Returns
    -------
    dict
        Parsed JSON response.
    """
    for attempt in range(max_retries):
        try:
            response = requests.get(BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
            if response.status_code == 404:
                return {"results": []}
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"    [RETRY] HTTP {response.status_code}. "
                      f"Waiting {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"    [ERROR] Failed after {max_retries} attempts: {e}")
                return {"results": []}
        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"    [ERROR] Connection failed: {e}")
                return {"results": []}

    return {"results": []}


def extract_report_features(report: dict, drug_class: str,
                            query_drug: str) -> dict:
    """
    Extract structured features from a single FAERS report JSON.

    This function flattens the nested JSON structure into a flat dictionary
    suitable for tabular analysis. It handles missing fields gracefully,
    as FAERS data quality varies significantly.

    Parameters
    ----------
    report : dict
        Single report from the openFDA API results.
    drug_class : str
        Therapeutic category (e.g., 'Antidepressants').
    query_drug : str
        The generic drug name used in the query.

    Returns
    -------
    dict
        Flat dictionary of extracted features.
    """
    patient = report.get("patient", {})

    # --- Patient Demographics ---
    age = patient.get("patientonsetage")
    age_unit = patient.get("patientonsetageunit", "801")  # 801 = years

    # Normalize age to years (FAERS stores in various units)
    # 800=decade, 801=year, 802=month, 803=week, 804=day, 805=hour
    if age is not None:
        age = float(age)
        if age_unit == "800":
            age *= 10
        elif age_unit == "802":
            age /= 12
        elif age_unit == "803":
            age /= 52
        elif age_unit == "804":
            age /= 365.25
        elif age_unit == "805":
            age /= 8760

    sex = patient.get("patientsex")  # 0=unknown, 1=male, 2=female
    weight = patient.get("patientweight")  # kg

    # --- Reactions ---
    reactions = patient.get("reaction", [])
    n_reactions = len(reactions)
    reaction_terms = [r.get("reactionmeddrapt", "") for r in reactions]

    # Reaction outcomes (1=recovered, 2=recovering, 3=not recovered,
    # 4=recovered with sequelae, 5=fatal, 6=unknown)
    outcomes = [r.get("reactionoutcome", "6") for r in reactions]
    has_fatal_outcome = "5" in outcomes

    # --- Drugs ---
    drugs = patient.get("drug", [])
    n_drugs = len(drugs)

    # Count by drug characterization:
    # 1=suspect, 2=concomitant, 3=interacting
    n_suspect = sum(1 for d in drugs if d.get("drugcharacterization") == "1")
    n_concomitant = sum(1 for d in drugs if d.get("drugcharacterization") == "2")
    n_interacting = sum(1 for d in drugs if d.get("drugcharacterization") == "3")

    # Primary drug route of administration
    primary_drug = next(
        (d for d in drugs if d.get("drugcharacterization") == "1"),
        drugs[0] if drugs else {}
    )
    route = primary_drug.get("drugadministrationroute", "unknown")
    indication = primary_drug.get("drugindication", "unknown")

    # --- Seriousness (TARGET and related flags) ---
    # These are our prediction targets and related severity indicators
    serious = report.get("serious", "2")  # 1=serious, 2=not serious
    hospitalization = report.get("seriousnesshospitalization", "0")
    death = report.get("seriousnessdeath", "0")
    life_threatening = report.get("seriousnesslifethreatening", "0")
    disability = report.get("seriousnessdisabling", "0")
    other_serious = report.get("seriousnessother", "0")

    # --- Report Metadata ---
    # Reporter qualification: 1=physician, 2=pharmacist, 3=other HCP,
    # 4=lawyer, 5=consumer
    reporter_qual = (
        report.get("primarysource", {}).get("qualification", "5")
    )
    country = report.get("primarysourcecountry", "unknown")
    report_type = report.get("reporttype", "0")

    return {
        # Patient
        "patient_age": age,
        "patient_sex": sex,
        "patient_weight": float(weight) if weight else None,
        # Reactions
        "n_reactions": n_reactions,
        "reaction_terms": "|".join(reaction_terms),
        "has_fatal_outcome": 1 if has_fatal_outcome else 0,
        # Drugs
        "n_drugs_total": n_drugs,
        "n_suspect_drugs": n_suspect,
        "n_concomitant_drugs": n_concomitant,
        "n_interacting_drugs": n_interacting,
        "drug_route": route,
        "drug_indication": indication,
        "query_drug": query_drug,
        "drug_class": drug_class,
        # Seriousness
        "is_serious": int(serious == "1"),
        "seriousness_hospitalization": int(hospitalization == "1"),
        "seriousness_death": int(death == "1"),
        "seriousness_life_threatening": int(life_threatening == "1"),
        "seriousness_disability": int(disability == "1"),
        "seriousness_other": int(other_serious == "1"),
        # Metadata
        "reporter_qualification": reporter_qual,
        "country": country,
        "report_type": report_type,
    }


# =============================================================================
# MAIN COLLECTION PIPELINE
# =============================================================================

def collect_reports():
    """
    Main pipeline: iterate through drug classes and collect individual reports.

    For each drug, we paginate through the API results collecting up to
    REPORTS_PER_DRUG reports. We intentionally sample from diverse therapeutic
    categories to create a heterogeneous dataset suitable for ML.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    all_records = []
    total_drugs = sum(len(v) for v in DRUG_QUERIES.values())
    drug_counter = 0

    for drug_class, drugs in DRUG_QUERIES.items():
        print(f"\n{'=' * 60}")
        print(f"Drug Class: {drug_class} ({len(drugs)} drugs)")
        print(f"{'=' * 60}")

        for drug_name in drugs:
            drug_counter += 1
            print(f"\n  [{drug_counter}/{total_drugs}] "
                  f"Collecting: {drug_name}...")

            collected = 0
            skip = 0

            while collected < REPORTS_PER_DRUG:
                batch_size = min(MAX_PER_REQUEST,
                                REPORTS_PER_DRUG - collected)
                params = {
                    "search": (
                        f'patient.drug.openfda.generic_name:"{drug_name}"'
                    ),
                    "limit": batch_size,
                    "skip": skip,
                }

                data = query_openfda(params)
                results = data.get("results", [])

                if not results:
                    break  # No more results available

                for report in results:
                    features = extract_report_features(
                        report, drug_class, drug_name
                    )
                    all_records.append(features)

                collected += len(results)
                skip += len(results)

                # Respect API limits
                time.sleep(REQUEST_DELAY)

                # Progress indicator
                if collected % 500 == 0:
                    print(f"    ...collected {collected} reports")

            print(f"  ✓ {drug_name}: {collected} reports collected")

    # Save to CSV
    df = pd.DataFrame(all_records)

    # Quick summary
    print(f"\n{'=' * 60}")
    print("COLLECTION SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total reports collected: {len(df):,}")
    print(f"Drug classes: {df['drug_class'].nunique()}")
    print(f"Unique drugs: {df['query_drug'].nunique()}")
    print(f"\nTarget variable distribution:")
    print(f"  Hospitalized:     "
          f"{df['seriousness_hospitalization'].sum():,} "
          f"({df['seriousness_hospitalization'].mean():.1%})")
    print(f"  Not hospitalized: "
          f"{(~df['seriousness_hospitalization'].astype(bool)).sum():,} "
          f"({1 - df['seriousness_hospitalization'].mean():.1%})")
    print(f"\nMissing data:")
    print(f"  Age:    {df['patient_age'].isna().sum():,} "
          f"({df['patient_age'].isna().mean():.1%})")
    print(f"  Sex:    {df['patient_sex'].isna().sum():,} "
          f"({df['patient_sex'].isna().mean():.1%})")
    print(f"  Weight: {df['patient_weight'].isna().sum():,} "
          f"({df['patient_weight'].isna().mean():.1%})")

    output_path = os.path.join(DATA_DIR, "faers_reports_raw.csv")
    df.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")
    print(f"File size: {os.path.getsize(output_path) / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    collect_reports()
