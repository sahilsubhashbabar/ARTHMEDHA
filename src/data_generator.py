
import numpy as np
import pandas as pd
from pathlib import Path


# Project root directory
ROOT = Path(__file__).resolve().parents[1]


def generate_data(n=10_000, seed=42):

    if n < 100:
        raise ValueError(
            "n must be at least 100 to test data-quality issues."
        )

    rng = np.random.default_rng(seed)

    # ------------------------------------------------
    # 1. CUSTOMER AND LOAN INFORMATION
    # ------------------------------------------------

    income = rng.lognormal(
        mean=10.8,
        sigma=0.5,
        size=n
    ).round().astype(int)

    loan_amount = (
        income * rng.uniform(0.5, 4.0, size=n)
    ).round().astype(int)

    credit_score = np.clip(
        rng.normal(680, 70, size=n),
        300,
        850
    ).round()

    debt_to_income = np.clip(
        rng.normal(0.35, 0.12, size=n),
        0.05,
        0.90
    ).round(2)

    employment = rng.choice(
        ["Salaried", "Self-employed", "Unemployed"],
        size=n,
        p=[0.65, 0.28, 0.07]
    )

    previous_defaults = np.minimum(
        rng.poisson(0.15, size=n),
        3
    )

    loan_tenure = rng.choice(
        [12, 24, 36, 60, 84],
        size=n
    )

    # ------------------------------------------------
    # 2. EMPLOYEE AND APPROVAL INFORMATION
    # ------------------------------------------------

    employee_ids = np.array([
        f"EMP{i:03d}" for i in range(1, 41)
    ])

    maker_index = rng.integers(
        0, len(employee_ids), size=n
    )

    # Initially ensure maker and checker are different
    checker_index = rng.integers(
        0, len(employee_ids) - 1, size=n
    )

    checker_index += checker_index >= maker_index

    maker_id = employee_ids[maker_index]
    checker_id = employee_ids[checker_index]

    # Deliberately inject 2% maker-checker violations
    same_person_mask = rng.random(n) < 0.02

    checker_id[same_person_mask] = maker_id[same_person_mask]

    # ------------------------------------------------
    # 3. LOAN APPROVAL INFORMATION
    # ------------------------------------------------

    approval_status = np.where(
        rng.random(n) < 0.85,
        "Approved",
        "Rejected"
    )

    approved_mask = approval_status == "Approved"

    approval_amount = np.where(
        approved_mask,
        loan_amount,
        0
    )

    # Normal authorized limits are higher than loan amounts
    authorised_limit = (
        loan_amount * rng.uniform(1.10, 3.00, size=n)
    ).round().astype(int)

    # Deliberately inject authorization-limit violations
    approved_indices = np.flatnonzero(approved_mask)

    breach_count = int(
        round(0.03 * len(approved_indices))
    )

    if breach_count > 0:

        breach_indices = rng.choice(
            approved_indices,
            size=breach_count,
            replace=False
        )

        authorised_limit[breach_indices] = (
            loan_amount[breach_indices]
            * rng.uniform(0.50, 0.95, size=breach_count)
        ).round().astype(int)

    # ------------------------------------------------
    # 4. INTERNAL CONTROL INFORMATION
    # ------------------------------------------------

    kyc_verified = rng.binomial(
        1, 0.97, size=n
    )

    documents_verified = rng.binomial(
        1, 0.95, size=n
    )

    override_flag = rng.binomial(
        1, 0.04, size=n
    )

    processing_days = (
        rng.poisson(4, size=n) + 1
    )

    # ------------------------------------------------
    # 5. LOAN DEFAULT PROBABILITY
    # ------------------------------------------------

    employment_effect = np.select(
        [
            employment == "Unemployed",
            employment == "Self-employed"
        ],
        [0.9, 0.3],
        default=0.0
    )

    log_odds = (
        -2.9
        + (700 - credit_score) / 60
        + 3.0 * (debt_to_income - 0.35)
        + 0.8 * previous_defaults
        + 0.3 * (loan_amount / income - 2)
        + employment_effect
    )

    default_probability = (
        1 / (1 + np.exp(-log_odds))
    )

    # Only approved loans have an observed repayment outcome
    loan_default = np.full(
        n, np.nan, dtype=float
    )

    loan_default[approved_mask] = rng.binomial(
        1,
        default_probability[approved_mask]
    )

    # ------------------------------------------------
    # 6. CREATE DATAFRAME
    # ------------------------------------------------

    df = pd.DataFrame({

        "application_id": [
            f"APP{i:05d}" for i in range(1, n + 1)
        ],

        "customer_id": [
            f"CUST{i:05d}"
            for i in rng.integers(1, 8001, size=n)
        ],

        "applicant_income": income,
        "loan_amount": loan_amount,
        "credit_score": credit_score,
        "employment_status": employment,
        "debt_to_income": debt_to_income,
        "loan_tenure": loan_tenure,
        "previous_defaults": previous_defaults,

        "kyc_verified": kyc_verified,
        "documents_verified": documents_verified,

        "maker_id": maker_id,
        "checker_id": checker_id,

        "approval_status": approval_status,
        "approval_amount": approval_amount,
        "authorised_limit": authorised_limit,

        "override_flag": override_flag,
        "processing_days": processing_days,

        "loan_default": loan_default
    })

    # ------------------------------------------------
    # 7. INJECT DATA QUALITY PROBLEMS
    # ------------------------------------------------

    # Approximately 1% missing credit scores
    missing_count = max(
        1, int(round(0.01 * n))
    )

    missing_indices = rng.choice(
        n,
        size=missing_count,
        replace=False
    )

    df.loc[missing_indices, "credit_score"] = np.nan

    # Add 50 duplicate records deliberately
    duplicate_count = min(50, n)

    duplicates = df.sample(
        n=duplicate_count,
        random_state=seed
    )

    df = pd.concat(
        [df, duplicates],
        ignore_index=True
    )

    return df


# ------------------------------------------------
# 8. GENERATE AND SAVE DATASET
# ------------------------------------------------

if __name__ == "__main__":

    df = generate_data()

    output = (
        ROOT / "data" / "synthetic"
        / "loan_applications.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output, index=False)

    approved_rows = df[
        df["approval_status"] == "Approved"
    ]

    print("\nARTHMEDHA DATASET GENERATED SUCCESSFULLY!")

    print("--------------------------------------")

    print("Total rows:", len(df))

    print(
        "Unique applications:",
        df["application_id"].nunique()
    )

    print(
        "Duplicate records:",
        df.duplicated().sum()
    )

    print(
        "Missing credit scores:",
        df["credit_score"].isna().sum()
    )

    print(
        "Approved loan default rate:",
        round(approved_rows["loan_default"].mean(), 3)
    )

    print("--------------------------------------")

    print("File saved at:", output)

    print("\nFirst five records:")

    print(df.head())
