import sqlite3
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DATABASE_PATH = ROOT / "database" / "arthmedha.db"

OUTPUT_PATH = (
    ROOT / "data" / "processed" / "control_exceptions.csv"
)


# Each test includes a predefined severity and evidence rule.
CONTROL_TESTS = [

    (
        "KYC verification missing",
        "High",
        "Control exception",
        """
        SELECT
            application_id,
            'KYC verification missing on approved application'
            AS evidence
        FROM loan_applications
        WHERE kyc_verified = 0
        AND approval_status = 'Approved'
        """
    ),

    (
        "Maker-checker violation",
        "High",
        "Control exception",
        """
        SELECT
            application_id,
            'Maker and checker are the same employee'
            AS evidence
        FROM loan_applications
        WHERE maker_id = checker_id
        AND approval_status = 'Approved'
        """
    ),

    (
        "Document verification failure",
        "Medium",
        "Control exception",
        """
        SELECT
            application_id,
            'Documents not verified on approved application'
            AS evidence
        FROM loan_applications
        WHERE documents_verified = 0
        AND approval_status = 'Approved'
        """
    ),

    (
        "Approval limit exceeded",
        "High",
        "Control exception",
        """
        SELECT
            application_id,
            'Approval amount exceeds authorised limit'
            AS evidence
        FROM loan_applications
        WHERE approval_amount > authorised_limit
        AND approval_status = 'Approved'
        """
    ),

    (
        "Manual override requiring review",
        "Medium",
        "Review indicator",
        """
        SELECT
            application_id,
            'Manual override requires supporting justification'
            AS evidence
        FROM loan_applications
        WHERE override_flag = 1
        AND approval_status = 'Approved'
        """
    ),

    (
        "Processing time above illustrative 10-day threshold",
        "Low",
        "Operational indicator",
        """
        SELECT
            application_id,
            'Processing time exceeded illustrative 10-day threshold'
            AS evidence
        FROM loan_applications
        WHERE processing_days > 10
        """
    )
]


def run_control_tests():

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            "Database not found. "
            "Run python -m src.database_setup first."
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DATABASE_PATH)

    all_findings = []

    try:

        for name, severity, category, query in CONTROL_TESTS:

            result = pd.read_sql_query(
                query,
                connection
            )

            print(f"{name}: {len(result)}")

            for row in result.itertuples(index=False):

                all_findings.append({

                    "application_id": row.application_id,

                    "risk_type": name,

                    "severity": severity,

                    "finding_category": category,

                    "evidence": row.evidence

                })

    finally:

        connection.close()

    columns = [
        "application_id",
        "risk_type",
        "severity",
        "finding_category",
        "evidence"
    ]

    findings = pd.DataFrame(
        all_findings,
        columns=columns
    )

    findings.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nCONTROL TESTING COMPLETED")
    print("-------------------------")

    print("Total findings:", len(findings))

    print("\nFindings by risk type:")

    if not findings.empty:

        print(
            findings["risk_type"].value_counts()
        )

    print("\nOutput saved:", OUTPUT_PATH)

    return findings


if __name__ == "__main__":
    run_control_tests()