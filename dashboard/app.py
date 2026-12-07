from __future__ import annotations

import json
import sys
from datetime import datetime
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# ---------------------------------------------------------------------
# 1. PROJECT PATHS AND IMPORTS
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from genai.risk_summarizer import generate_risk_summary  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

APPS_PATH = PROCESSED / "loan_clean.csv"
SCORES_PATH = PROCESSED / "risk_scores.csv"
FINDINGS_PATH = PROCESSED / "control_exceptions.csv"
METRICS_PATH = PROCESSED / "metrics.json"
MODEL_PATH = PROCESSED / "risk_model.pkl"
SHAP_PATH = REPORTS / "shap_summary.png"

RISK_BANDS = ["Low", "Medium", "High"]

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
        "Review the override justification and retain supporting evidence.",
    "Processing time above illustrative 10-day threshold":
        "Review the processing delay against the applicable service-level policy.",
}

CATEGORIES = {
    "KYC verification missing": "Compliance",
    "Maker-checker violation": "Operational control",
    "Document verification failure": "Compliance",
    "Approval limit exceeded": "Approval authority",
    "Manual override requiring review": "Operational control",
    "Processing time above illustrative 10-day threshold": "Operational indicator",
}


# ---------------------------------------------------------------------
# 2. STREAMLIT CONFIGURATION AND STYLING
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="ARTHMEDHA | Risk & Controls",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
        [data-testid="stMetric"] {
            background: #f5f7fb;
            border: 1px solid #e4e9f2;
            padding: 13px 15px;
            border-radius: 10px;
        }
        [data-testid="stSidebar"] {
            background: #101b33;
        }
        [data-testid="stSidebar"] * {color: #f4f6fb;}
        .arthmedha-caption {color: #64748b; font-size: 0.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# 3. LOAD AND VALIDATE PIPELINE OUTPUTS
# ---------------------------------------------------------------------

@st.cache_data(show_spinner="Loading ARTHMEDHA data...")
def load_data():
    apps = pd.read_csv(APPS_PATH, dtype={"application_id": str})
    scores = pd.read_csv(SCORES_PATH, dtype={"application_id": str})
    findings = pd.read_csv(FINDINGS_PATH, dtype={"application_id": str})

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    apps["application_id"] = apps["application_id"].astype(str)
    scores["application_id"] = scores["application_id"].astype(str)
    findings["application_id"] = findings["application_id"].astype(str)

    return apps, scores, findings, metrics


@st.cache_resource(show_spinner="Loading trained model...")
def load_model():
    return joblib.load(MODEL_PATH)


required_files = [APPS_PATH, SCORES_PATH, FINDINGS_PATH, METRICS_PATH, MODEL_PATH]
missing_files = [path for path in required_files if not path.exists()]

if missing_files:
    st.error("Some ARTHMEDHA pipeline outputs are missing.")
    st.write("Run the following commands from the project root, in order:")
    st.code(
        "python -m src.data_cleaning\n"
        "python -m src.database_setup\n"
        "python -m src.control_testing\n"
        "python -m src.model_training",
        language="powershell",
    )
    st.write("Missing files:")
    for path in missing_files:
        st.write(f"- `{path.relative_to(ROOT)}`")
    st.stop()

apps, scores, findings, metrics = load_data()

required_app_columns = {"application_id", "approval_status", "loan_amount"}
required_score_columns = {
    "application_id",
    "predicted_default_probability",
    "risk_band",
    "actual_loan_default",
}
required_finding_columns = {
    "application_id",
    "risk_type",
    "severity",
    "finding_category",
    "evidence",
}

if not required_app_columns.issubset(apps.columns):
    st.error(f"loan_clean.csv is missing columns: {sorted(required_app_columns - set(apps.columns))}")
    st.stop()

if not required_score_columns.issubset(scores.columns):
    st.error(f"risk_scores.csv is missing columns: {sorted(required_score_columns - set(scores.columns))}")
    st.stop()

if not required_finding_columns.issubset(findings.columns):
    st.error(f"control_exceptions.csv is missing columns: {sorted(required_finding_columns - set(findings.columns))}")
    st.stop()


# ---------------------------------------------------------------------
# 4. REUSABLE HELPERS
# ---------------------------------------------------------------------

def build_risk_register(source: pd.DataFrame) -> pd.DataFrame:
    register = source.copy()

    if register.empty:
        return pd.DataFrame(
            columns=[
                "risk_id", "application_id", "risk_type", "category",
                "severity", "evidence", "recommendation", "status"
            ]
        )

    register.insert(
        0,
        "risk_id",
        [f"RISK{i:05d}" for i in range(1, len(register) + 1)],
    )
    register["category"] = register["risk_type"].map(CATEGORIES).fillna("Other")
    register["recommendation"] = register["risk_type"].map(RECOMMENDATIONS).fillna(
        "Review the application and validate the supporting evidence."
    )
    register["status"] = "Pending review"

    return register[
        [
            "risk_id", "application_id", "risk_type", "category",
            "severity", "evidence", "recommendation", "status"
        ]
    ]


def filter_text(data: pd.DataFrame, search: str) -> pd.DataFrame:
    if not search.strip() or data.empty:
        return data

    mask = data.astype(str).apply(
        lambda column: column.str.contains(search, case=False, na=False)
    ).any(axis=1)

    return data.loc[mask]


def make_pdf_report(
    application_data: pd.DataFrame,
    score_data: pd.DataFrame,
    finding_data: pd.DataFrame,
    model_metrics: dict,
) -> bytes:
    """Create an executive PDF report from the current synthetic project outputs."""

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    )

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    )

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="SmallNote",
            parent=styles["BodyText"],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#475569"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#172554"),
            spaceBefore=10,
            spaceAfter=6,
        )
    )

    total_apps = len(application_data)
    scored_apps = score_data["application_id"].nunique()
    exception_count = len(finding_data)
    affected_apps = (
        finding_data["application_id"].nunique()
        if not finding_data.empty else 0
    )

    severity_counts = (
        finding_data["severity"].value_counts().to_dict()
        if not finding_data.empty else {}
    )

    story = [
        Paragraph("ARTHMEDHA", styles["Title"]),
        Paragraph("Synthetic Loan Risk & Internal Controls Report", styles["Heading2"]),
        Paragraph(
            f"Report generated: {datetime.now().astimezone().strftime('%d %B %Y, %I:%M %p %Z')}",
            styles["SmallNote"],
        ),
        Spacer(1, 8),
        Paragraph("Executive summary", styles["SectionHeading"]),
        Paragraph(
            "This report summarises the synthetic loan-application dataset, "
            "the held-out sample scored by the demonstration model, and the "
            "rule-based control findings produced by ARTHMEDHA.",
            styles["BodyText"],
        ),
        Spacer(1, 8),
    ]

    summary_rows = [
        ["Measure", "Result"],
        ["Applications in cleaned dataset", f"{total_apps:,}"],
        ["Applications with saved test-sample scores", f"{scored_apps:,}"],
        ["Control findings", f"{exception_count:,}"],
        ["Applications with one or more findings", f"{affected_apps:,}"],
        ["High-severity findings", f"{severity_counts.get('High', 0):,}"],
        ["Medium-severity findings", f"{severity_counts.get('Medium', 0):,}"],
        ["Low-severity findings", f"{severity_counts.get('Low', 0):,}"],
    ]

    summary_table = Table(summary_rows, colWidths=[105 * mm, 55 * mm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#172554")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([summary_table, Spacer(1, 10)])

    story.append(Paragraph("Model performance", styles["SectionHeading"]))
    model_rows = [["Metric", "Value"]]
    for metric_name in ["roc_auc", "pr_auc", "precision", "recall", "f1_score"]:
        if metric_name in model_metrics:
            model_rows.append([metric_name.replace("_", " ").upper(), f"{model_metrics[metric_name]:.3f}"])
    if len(model_rows) == 1:
        model_rows.append(["Metrics", "Not available"])

    model_table = Table(model_rows, colWidths=[105 * mm, 55 * mm])
    model_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#172554")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([model_table, Spacer(1, 10)])

    story.append(Paragraph("Control findings by type", styles["SectionHeading"]))
    if finding_data.empty:
        story.append(Paragraph("No control findings were recorded.", styles["BodyText"]))
    else:
        grouped = (
            finding_data.groupby(["risk_type", "severity"])
            .size()
            .reset_index(name="count")
            .sort_values(["severity", "count"], ascending=[True, False])
        )
        type_rows = [["Finding type", "Severity", "Count"]]
        for row in grouped.itertuples(index=False):
            type_rows.append([str(row.risk_type), str(row.severity), str(row.count)])

        type_table = Table(type_rows, colWidths=[95 * mm, 35 * mm, 30 * mm], repeatRows=1)
        type_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#172554")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.extend([type_table, Spacer(1, 10)])

    story.append(Paragraph("Recommended review actions", styles["SectionHeading"]))
    for risk_type, recommendation in RECOMMENDATIONS.items():
        if not finding_data.empty and (finding_data["risk_type"] == risk_type).any():
            story.append(
                Paragraph(
                    f"<b>{escape(risk_type)}:</b> {escape(recommendation)}",
                    styles["BodyText"],
                )
            )
            story.append(Spacer(1, 3))

    story.extend(
        [
            Spacer(1, 8),
            Paragraph("Limitations and important notes", styles["SectionHeading"]),
            Paragraph(
                "All records in this portfolio demonstration are synthetic. "
                "The generated default outcomes follow an artificial probability "
                "process; model metrics do not establish real-world banking "
                "predictive performance. Saved model scores cover the held-out "
                "test sample, not every application. Risk bands and control "
                "severity rules are illustrative. Findings require human "
                "validation and must not be treated as proof of fraud or as "
                "automated loan approval or rejection decisions.",
                styles["SmallNote"],
            ),
        ]
    )

    document.build(story)
    return buffer.getvalue()


# ---------------------------------------------------------------------
# 5. SIDEBAR NAVIGATION
# ---------------------------------------------------------------------

st.sidebar.title("ARTHMEDHA")
st.sidebar.caption("Loan Risk & Internal Controls Analytics")
page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Control Monitoring",
        "Application Review",
        "Model Performance",
        "Risk Register",
        "Reports & Downloads",
    ],
)
st.sidebar.divider()
st.sidebar.caption("Portfolio prototype · Synthetic data only")


# ---------------------------------------------------------------------
# 6. EXECUTIVE OVERVIEW
# ---------------------------------------------------------------------

if page == "Executive Overview":
    st.title("Executive Overview")
    st.caption(
        "Portfolio-level view of the synthetic loan dataset, saved model scores, "
        "and rule-based control findings."
    )

    high_risk_count = int((scores["risk_band"] == "High").sum())
    affected_apps = findings["application_id"].nunique() if not findings.empty else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Applications", f"{len(apps):,}")
    c2.metric("Model-scored test cases", f"{scores['application_id'].nunique():,}")
    c3.metric("High model-risk band", f"{high_risk_count:,}")
    c4.metric("Control findings", f"{len(findings):,}")
    c5.metric("Applications with findings", f"{affected_apps:,}")

    st.info(
        "Model-risk counts refer only to the held-out test sample saved by the training script. "
        "They are not scores for the entire application population."
    )

    left, right = st.columns(2)

    with left:
        band_counts = (
            scores["risk_band"]
            .value_counts()
            .reindex(RISK_BANDS, fill_value=0)
            .rename_axis("Risk band")
            .reset_index(name="Applications")
        )
        fig = px.bar(
            band_counts,
            x="Risk band",
            y="Applications",
            title="Model risk-band distribution (test sample)",
            category_orders={"Risk band": RISK_BANDS},
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        if findings.empty:
            st.info("No control findings are available.")
        else:
            by_type = (
                findings.groupby(["risk_type", "severity"])
                .size()
                .reset_index(name="Findings")
            )
            fig = px.bar(
                by_type,
                x="risk_type",
                y="Findings",
                color="severity",
                title="Control findings by type and severity",
            )
            fig.update_layout(xaxis_title="Finding type", xaxis_tickangle=-25)
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Observed outcomes in the held-out test sample")
    outcome_counts = (
        scores["actual_loan_default"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
        .rename(index={0: "No default", 1: "Default"})
        .rename_axis("Observed outcome")
        .reset_index(name="Applications")
    )
    outcome_fig = px.pie(
        outcome_counts,
        names="Observed outcome",
        values="Applications",
        hole=0.45,
        title="Observed default outcomes (test sample only)",
    )
    st.plotly_chart(outcome_fig, use_container_width=True)

    st.caption(
        "The default outcome is an artificially generated label. It is included "
        "to demonstrate evaluation and analysis, not to represent actual repayment history."
    )


# ---------------------------------------------------------------------
# 7. CONTROL MONITORING
# ---------------------------------------------------------------------

elif page == "Control Monitoring":
    st.title("Control Monitoring")
    st.caption("Review rule-based control exceptions and operational indicators.")

    if findings.empty:
        st.success("No control findings are currently recorded.")
    else:
        f1, f2, f3 = st.columns([1, 1, 2])

        severity_options = ["All"] + sorted(findings["severity"].dropna().unique().tolist())
        type_options = ["All"] + sorted(findings["risk_type"].dropna().unique().tolist())

        selected_severity = f1.selectbox("Severity", severity_options)
        selected_type = f2.selectbox("Finding type", type_options)
        search = f3.text_input("Search application ID or evidence")

        filtered = findings.copy()

        if selected_severity != "All":
            filtered = filtered[filtered["severity"] == selected_severity]

        if selected_type != "All":
            filtered = filtered[filtered["risk_type"] == selected_type]

        filtered = filter_text(filtered, search)

        st.write(f"**{len(filtered):,} finding records** match the selected filters.")

        application_detail_columns = [
            column for column in [
                "application_id", "customer_id", "approval_status",
                "loan_amount", "maker_id", "checker_id",
                "approval_amount", "authorised_limit"
            ]
            if column in apps.columns
        ]

        details = apps[application_detail_columns].drop_duplicates("application_id")
        display_data = filtered.merge(details, on="application_id", how="left")

        display_columns = [
            column for column in [
                "application_id", "risk_type", "severity", "finding_category",
                "evidence", "approval_status", "loan_amount",
                "maker_id", "checker_id", "approval_amount", "authorised_limit"
            ]
            if column in display_data.columns
        ]

        st.dataframe(
            display_data[display_columns],
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download filtered findings (CSV)",
            data=display_data.to_csv(index=False).encode("utf-8"),
            file_name="arthmedha_filtered_control_findings.csv",
            mime="text/csv",
        )

        st.warning(
            "A rule trigger is an item for review, not proof of fraud or misconduct. "
            "Confirm the applicable policy and supporting evidence before concluding."
        )


# ---------------------------------------------------------------------
# 8. APPLICATION REVIEW AND HYPOTHETICAL SCORING
# ---------------------------------------------------------------------

elif page == "Application Review":
    st.title("Application Review")
    st.caption("Review a saved test-sample prediction or score a hypothetical synthetic application.")

    saved_ids = sorted(scores["application_id"].dropna().unique().tolist())

    selected_id = st.selectbox("Select a model-scored application", saved_ids)

    score_row = scores.loc[scores["application_id"] == selected_id].iloc[0]
    app_matches = apps.loc[apps["application_id"] == selected_id]
    finding_matches = findings.loc[findings["application_id"] == selected_id]

    probability = float(score_row["predicted_default_probability"])
    risk_band = str(score_row["risk_band"])

    a, b, c = st.columns(3)
    a.metric("Predicted default score", f"{probability:.1%}")
    b.metric("Illustrative model risk band", risk_band)

    observed = score_row["actual_loan_default"]
    observed_label = "Default" if int(observed) == 1 else "No default"
    c.metric("Held-out test label", observed_label)

    if not app_matches.empty:
        st.subheader("Application details")
        detail_fields = [
            field for field in [
                "application_id", "customer_id", "approval_status",
                "applicant_income", "loan_amount", "credit_score",
                "employment_status", "debt_to_income", "loan_tenure",
                "previous_defaults", "kyc_verified", "documents_verified"
            ]
            if field in app_matches.columns
        ]
        st.dataframe(app_matches[detail_fields], use_container_width=True, hide_index=True)

    st.subheader("Control findings for this application")
    if finding_matches.empty:
        st.success("No control findings were recorded for this application.")
    else:
        st.dataframe(
            finding_matches[
                ["risk_type", "severity", "finding_category", "evidence"]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Structured risk summary")
    try:
        summary = generate_risk_summary(
            selected_id,
            findings,
            scores,
        )
        summary_json = json.dumps(summary, indent=4, ensure_ascii=False)
        st.json(summary)
        st.download_button(
            "Download application summary (JSON)",
            data=summary_json.encode("utf-8"),
            file_name=f"{selected_id}_risk_summary.json",
            mime="application/json",
        )
    except Exception as error:
        st.error(f"Could not generate the risk summary: {error}")

    st.divider()
    st.subheader("Score a hypothetical application")
    st.caption(
        "This form uses the saved model to score fictional inputs. It does not approve or reject a loan."
    )

    with st.form("hypothetical_application_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            income = st.number_input("Applicant annual income (₹)", min_value=1_000, value=540_000, step=10_000)
            loan_amount = st.number_input("Loan amount (₹)", min_value=1_000, value=250_000, step=10_000)
            credit_score = st.number_input("Credit score", min_value=300, max_value=850, value=650, step=1)
        with col2:
            dti = st.number_input("Debt-to-income ratio", min_value=0.05, max_value=0.90, value=0.35, step=0.01)
            previous_defaults = st.number_input("Previous defaults", min_value=0, max_value=3, value=0, step=1)
        with col3:
            tenure = st.selectbox("Loan tenure (months)", [12, 24, 36, 60, 84], index=2)
            employment = st.selectbox("Employment status", ["Salaried", "Self-employed", "Unemployed"])

        submitted = st.form_submit_button("Calculate illustrative risk score")

    if submitted:
        hypothetical = pd.DataFrame(
            [{
                "applicant_income": income,
                "loan_amount": loan_amount,
                "credit_score": credit_score,
                "debt_to_income": dti,
                "previous_defaults": previous_defaults,
                "loan_tenure": tenure,
                "employment_status": employment,
            }]
        )

        model = load_model()
        new_probability = float(model.predict_proba(hypothetical)[0, 1])

        if new_probability < 0.15:
            new_band = "Low"
        elif new_probability < 0.35:
            new_band = "Medium"
        else:
            new_band = "High"

        st.metric("Hypothetical predicted default score", f"{new_probability:.1%}", new_band)
        st.info(
            "Risk-band cutoffs are illustrative project thresholds. "
            "This score is not a calibrated probability of default and must not be used for a lending decision."
        )


# ---------------------------------------------------------------------
# 9. MODEL PERFORMANCE
# ---------------------------------------------------------------------

elif page == "Model Performance":
    st.title("Model Performance & Explainability")
    st.caption("Evaluation metrics saved during the held-out test evaluation.")

    metric_columns = st.columns(5)
    metric_specs = [
        ("ROC-AUC", "roc_auc"),
        ("PR-AUC", "pr_auc"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1_score"),
    ]

    for column, (label, key) in zip(metric_columns, metric_specs):
        value = metrics.get(key)
        column.metric(label, f"{float(value):.3f}" if value is not None else "N/A")

    m1, m2, m3 = st.columns(3)
    m1.metric("Training rows", f"{metrics.get('training_rows', 'N/A'):,}" if isinstance(metrics.get("training_rows"), int) else str(metrics.get("training_rows", "N/A")))
    m2.metric("Testing rows", f"{metrics.get('testing_rows', 'N/A'):,}" if isinstance(metrics.get("testing_rows"), int) else str(metrics.get("testing_rows", "N/A")))
    m3.metric("Classification threshold", str(metrics.get("threshold", "N/A")))

    st.subheader("SHAP global feature explanation")
    if SHAP_PATH.exists():
        st.image(str(SHAP_PATH), use_container_width=True)
    else:
        st.info("SHAP image is not available yet. Run: python -m src.shap_explainer")

    st.warning(
        "These metrics measure performance on a held-out sample from an artificially generated dataset. "
        "They do not demonstrate real-world credit-risk performance. The model output is advisory only."
    )


# ---------------------------------------------------------------------
# 10. RISK REGISTER
# ---------------------------------------------------------------------

elif page == "Risk Register":
    st.title("Risk Register")
    st.caption("Consolidated register of rule-triggered findings for human review.")

    register = build_risk_register(findings)

    if register.empty:
        st.success("The risk register currently has no findings.")
    else:
        f1, f2, f3 = st.columns([1, 1, 2])

        severities = ["All"] + sorted(register["severity"].dropna().unique().tolist())
        risk_types = ["All"] + sorted(register["risk_type"].dropna().unique().tolist())

        selected_severity = f1.selectbox("Filter severity", severities, key="register_severity")
        selected_risk = f2.selectbox("Filter risk type", risk_types, key="register_type")
        search = f3.text_input("Search register", key="register_search")

        filtered_register = register.copy()
        if selected_severity != "All":
            filtered_register = filtered_register[filtered_register["severity"] == selected_severity]
        if selected_risk != "All":
            filtered_register = filtered_register[filtered_register["risk_type"] == selected_risk]
        filtered_register = filter_text(filtered_register, search)

        st.write(f"**{len(filtered_register):,} register entries**")
        st.dataframe(filtered_register, use_container_width=True, hide_index=True)

        st.download_button(
            "Download risk register (CSV)",
            data=filtered_register.to_csv(index=False).encode("utf-8"),
            file_name="arthmedha_risk_register.csv",
            mime="text/csv",
        )

        st.caption(
            "Risk IDs are report-row identifiers generated for this export. "
            "Status defaults to Pending review; it is not connected to a live case-management workflow."
        )


# ---------------------------------------------------------------------
# 11. REPORTS AND DOWNLOADS
# ---------------------------------------------------------------------

elif page == "Reports & Downloads":
    st.title("Reports & Downloads")
    st.caption("Export the current synthetic analysis outputs for portfolio demonstration.")

    st.subheader("Executive PDF report")
    try:
        pdf_bytes = make_pdf_report(apps, scores, findings, metrics)
        st.download_button(
            "Download executive report (PDF)",
            data=pdf_bytes,
            file_name="ARTHMEDHA_Executive_Risk_Report.pdf",
            mime="application/pdf",
        )
    except ImportError:
        st.error("ReportLab is not installed. Run: python -m pip install reportlab")
    except Exception as error:
        st.error(f"Could not generate the PDF report: {error}")

    st.divider()
    st.subheader("CSV and JSON exports")

    c1, c2, c3 = st.columns(3)

    c1.download_button(
        "Download cleaned applications (CSV)",
        data=apps.to_csv(index=False).encode("utf-8"),
        file_name="arthmedha_cleaned_applications.csv",
        mime="text/csv",
    )

    c2.download_button(
        "Download control findings (CSV)",
        data=findings.to_csv(index=False).encode("utf-8"),
        file_name="arthmedha_control_findings.csv",
        mime="text/csv",
    )

    c3.download_button(
        "Download model risk scores (CSV)",
        data=scores.to_csv(index=False).encode("utf-8"),
        file_name="arthmedha_risk_scores.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download model metrics (JSON)",
        data=json.dumps(metrics, indent=4).encode("utf-8"),
        file_name="arthmedha_model_metrics.json",
        mime="application/json",
    )


# ---------------------------------------------------------------------
# 12. FOOTER
# ---------------------------------------------------------------------

st.divider()
st.markdown(
    "<p class='arthmedha-caption'>ARTHMEDHA is a portfolio demonstration built with synthetic data. "
    "Model scores and rule-triggered findings are advisory and require human review.</p>",
    unsafe_allow_html=True,
)
