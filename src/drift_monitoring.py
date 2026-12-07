import pandas as pd
import numpy as np

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REFERENCE_PATH = (
    ROOT / "data" / "processed" / "loan_clean.csv"
)

CURRENT_PATH = (
    ROOT / "data" / "raw" / "current_applications.csv"
)

OUTPUT_PATH = (
    ROOT / "reports" / "data_drift_report.csv"
)


FEATURES = [
    "applicant_income",
    "loan_amount",
    "credit_score",
    "debt_to_income"
]


def calculate_psi(reference, current, bins=10):

    reference = pd.Series(reference).dropna().astype(float)

    current = pd.Series(current).dropna().astype(float)

    if len(reference) < 10 or len(current) < 10:
        raise ValueError(
            "At least 10 non-missing records are required in each dataset."
        )

    # Create bins using reference data
    edges = np.unique(
        np.quantile(
            reference,
            np.linspace(0, 1, bins + 1)
        )
    )

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    expected = np.histogram(
        reference,
        bins=edges
    )[0]

    actual = np.histogram(
        current,
        bins=edges
    )[0]

    epsilon = 0.0001

    expected_pct = (
        expected + epsilon
    ) / (
        expected.sum() + epsilon * len(expected)
    )

    actual_pct = (
        actual + epsilon
    ) / (
        actual.sum() + epsilon * len(actual)
    )

    psi = np.sum(
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    )

    return float(psi)


def run_drift_monitoring():

    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(
            "Reference dataset not found."
        )

    # A separate current batch is required.
    if not CURRENT_PATH.exists():

        print(
            "Drift monitoring not executed."
        )

        print(
            "Add a separate incoming dataset at:"
        )

        print(CURRENT_PATH)

        print(
            "Do not compare the same dataset with itself."
        )

        return

    reference = pd.read_csv(REFERENCE_PATH)

    current = pd.read_csv(CURRENT_PATH)

    results = []

    for feature in FEATURES:

        if feature not in reference.columns:
            continue

        if feature not in current.columns:
            continue

        psi = calculate_psi(
            reference[feature],
            current[feature]
        )

        if psi < 0.10:
            interpretation = "Little distribution change"

        elif psi < 0.20:
            interpretation = "Moderate distribution change"

        else:
            interpretation = "Large distribution change"

        results.append({

            "feature": feature,

            "psi": round(psi, 4),

            "interpretation": interpretation

        })

    report = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nDATA DRIFT REPORT")

    print(report)

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    run_drift_monitoring()