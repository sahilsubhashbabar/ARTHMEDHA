import json
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

FINDINGS_PATH = (
    ROOT / "data" / "processed" / "control_exceptions.csv"
)

SCORES_PATH = (
    ROOT / "data" / "processed" / "risk_scores.csv"
)

OUTPUT_PATH = (
    ROOT / "reports" / "risk_summary.json"
)


# Recommendations based on predefined control rules.
RECOMMENDATIONS = {

    "KYC verification missing":
        "Complete KYC verification and escalate the application for review.",

    "Maker-checker violation":
        "Assign an independent checker and review the approval decision.",

    "Document verification failure":
        "Obtain and verify the missing documents before proceeding.",

    "Approval limit exceeded":
        "Obtain approval from an authorised higher-level approver.",

    "Manual override requiring review":
        "Review the override justification and maintain supporting evidence.",

    "Processing time above illustrative 10-day threshold":
        "Review process delays and investigate the cause of the delay."
}


SEVERITY_RANK = {
    "Low": 1,
    "Medium": 2,
    "High": 3
}


def generate_risk_summary(
    application_id,
    findings_df,
    scores_df
):

    # -----------------------------------
    # 1. GET APPLICATION FINDINGS
    # -----------------------------------

    application_findings = findings_df[
        findings_df["application_id"] == application_id
    ]

    # -----------------------------------
    # 2. GET ML RISK SCORE
    # -----------------------------------

    application_score = scores_df[
        scores_df["application_id"] == application_id
    ]

    if application_score.empty:
        probability = None
        risk_band = "Not available"

    else:

        record = application_score.iloc[0]

        probability = float(
            record["predicted_default_probability"]
        )

        risk_band = str(
            record["risk_band"]
        )

    # -----------------------------------
    # 3. PREPARE FINDINGS
    # -----------------------------------

    control_findings = []

    for _, finding in application_findings.iterrows():

        risk_type = finding["risk_type"]

        control_findings.append({

            "risk_type": risk_type,

            "severity": finding["severity"],

            "finding_category": finding["finding_category"],

            "evidence": finding["evidence"],

            "recommendation": RECOMMENDATIONS.get(
                risk_type,
                "Review the application and validate the supporting evidence."
            )

        })

    # -----------------------------------
    # 4. DETERMINE OVERALL CONTROL SEVERITY
    # -----------------------------------

    if control_findings:

        highest = max(
            control_findings,
            key=lambda x: SEVERITY_RANK.get(
                x["severity"], 0
            )
        )

        overall_severity = highest["severity"]

    else:

        overall_severity = "No control exception detected"

    # -----------------------------------
    # 5. CREATE STRUCTURED SUMMARY
    # -----------------------------------

    summary = {

        "application_id": str(application_id),

        "overall_control_severity": overall_severity,

        "number_of_findings": len(control_findings),

        "control_findings": control_findings,

        "predicted_default_probability": probability,

        "predicted_risk_band": risk_band,

        "important_notice": (
            "The default prediction is a model-generated estimate, "
            "not a confirmed default. Control findings require "
            "human validation. The dataset is synthetic."
        )

    }

    return summary


if __name__ == "__main__":

    findings_df = pd.read_csv(FINDINGS_PATH)

    scores_df = pd.read_csv(SCORES_PATH)

    if scores_df.empty:
        raise ValueError(
            "No risk scores available. Run model training first."
        )

    # Demonstrate the report using a test application
    sample_application_id = str(
        scores_df.iloc[0]["application_id"]
    )

    result = generate_risk_summary(
        sample_application_id,
        findings_df,
        scores_df
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w") as file:

        json.dump(
            result,
            file,
            indent=4
        )

    print("\nRISK SUMMARY GENERATED")

    print(json.dumps(result, indent=4))

    print("\nSaved:", OUTPUT_PATH)