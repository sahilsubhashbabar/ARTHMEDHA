REQUIRED_FIELDS = [
    "application_id",
    "overall_control_severity",
    "number_of_findings",
    "control_findings",
    "predicted_default_probability",
    "predicted_risk_band",
    "important_notice"
]

ALLOWED_SEVERITIES = [
    "Low",
    "Medium",
    "High",
    "No control exception detected"
]


def validate_summary(summary):

    if not isinstance(summary, dict):
        raise ValueError("Output must be a dictionary.")

    missing = [
        field for field in REQUIRED_FIELDS
        if field not in summary
    ]

    if missing:
        raise ValueError(
            f"Missing required fields: {missing}"
        )

    if summary["overall_control_severity"] not in ALLOWED_SEVERITIES:
        raise ValueError("Invalid overall severity.")

    if not isinstance(summary["control_findings"], list):
        raise ValueError("Control findings must be a list.")

    probability = summary["predicted_default_probability"]

    if probability is not None:
        if not 0 <= probability <= 1:
            raise ValueError("Invalid predicted probability.")

    return True