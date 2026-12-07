import pandas as pd
import numpy as np
from pathlib import Path


# Locate the project root
ROOT = Path(__file__).resolve().parents[1]

# Input and output paths
INPUT_PATH = ROOT / "data" / "synthetic" / "loan_applications.csv"

OUTPUT_PATH = ROOT / "data" / "processed" / "loan_clean.csv"

REPORT_PATH = ROOT / "data" / "processed" / "data_quality_report.csv"

MISSING_PATH = ROOT / "data" / "processed" / "missing_values_report.csv"


def clean_data():

    # Check whether generated dataset exists
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}. "
            "Run python -m src.data_generator first."
        )

    df = pd.read_csv(INPUT_PATH)

    print("\nARTHMEDHA DATA CLEANING")
    print("-----------------------")

    original_rows = len(df)

    print("Original shape:", df.shape)

    # Check required columns
    required_columns = [
        "application_id",
        "applicant_income",
        "loan_amount",
        "credit_score",
        "employment_status",
        "debt_to_income",
        "loan_tenure",
        "previous_defaults",
        "kyc_verified",
        "documents_verified",
        "maker_id",
        "checker_id",
        "approval_status",
        "approval_amount",
        "authorised_limit",
        "override_flag",
        "processing_days",
        "loan_default"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    # --------------------------------------
    # 1. DUPLICATE APPLICATION CHECK
    # --------------------------------------

    duplicate_count = int(
        df.duplicated(subset=["application_id"]).sum()
    )

    df = df.drop_duplicates(
        subset=["application_id"],
        keep="first"
    ).copy()

    print("Duplicate applications removed:", duplicate_count)

    # --------------------------------------
    # 2. VALIDATE FINANCIAL VALUES
    # --------------------------------------

    invalid_income = df["applicant_income"] <= 0
    invalid_loan = df["loan_amount"] <= 0

    invalid_income_count = int(invalid_income.sum())
    invalid_loan_count = int(invalid_loan.sum())

    valid_financial_rows = (
        df["applicant_income"].gt(0)
        & df["loan_amount"].gt(0)
    )

    df = df.loc[valid_financial_rows].copy()

    # --------------------------------------
    # 3. VALIDATE CREDIT SCORES
    # --------------------------------------

    invalid_credit = (
        df["credit_score"].notna()
        & ~df["credit_score"].between(300, 850)
    )

    invalid_credit_count = int(invalid_credit.sum())

    # Replace invalid scores with missing values.
    # Do not delete these applications.
    df.loc[invalid_credit, "credit_score"] = np.nan

    missing_credit_scores = int(
        df["credit_score"].isna().sum()
    )

    # --------------------------------------
    # 4. VALIDATE APPROVAL STATUS
    # --------------------------------------

    valid_status = ["Approved", "Rejected"]

    unknown_status = ~df["approval_status"].isin(valid_status)

    if unknown_status.any():
        raise ValueError(
            "Unexpected approval status found."
        )

    # Validate the target variable
    invalid_target = (
        df["loan_default"].notna()
        & ~df["loan_default"].isin([0, 1])
    )

    if invalid_target.any():
        raise ValueError(
            "Invalid loan_default values found."
        )

    # --------------------------------------
    # 5. CREATE ADDITIONAL FEATURE
    # --------------------------------------

    df["loan_to_income"] = (
        df["loan_amount"]
        / (df["applicant_income"] * 12)
    )

    df["loan_to_income"] = df["loan_to_income"].round(3)

    # loan_to_income means loan amount / annual income.

    # --------------------------------------
    # 6. SAVE CLEAN DATASET
    # --------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)

    # --------------------------------------
    # 7. GENERATE DATA QUALITY REPORT
    # --------------------------------------

    report = {
        "original_rows": original_rows,
        "duplicate_applications_removed": duplicate_count,
        "invalid_income_rows_removed": invalid_income_count,
        "invalid_loan_rows_removed": invalid_loan_count,
        "invalid_credit_scores_set_missing": invalid_credit_count,
        "missing_credit_scores_remaining": int(
            df["credit_score"].isna().sum()
        ),
        "cleaned_rows": len(df),
        "approved_applications": int(
            (df["approval_status"] == "Approved").sum()
        ),
        "rejected_applications": int(
            (df["approval_status"] == "Rejected").sum()
        ),
        "rejected_without_observed_default": int(
            (
                (df["approval_status"] == "Rejected")
                & df["loan_default"].isna()
            ).sum()
        )
    }

    pd.DataFrame([report]).to_csv(
        REPORT_PATH,
        index=False
    )

    df.isna().sum().rename(
        "missing_count"
    ).to_csv(MISSING_PATH)

    print("\nDATA QUALITY REPORT")
    print("-------------------")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nCleaned dataset saved:", OUTPUT_PATH)

    print("Data cleaning completed successfully!")

    return df


if __name__ == "__main__":
    clean_data()