import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)


# ---------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "loan_clean.csv"

MODEL_PATH = ROOT / "data" / "processed" / "risk_model.pkl"

X_TEST_PATH = ROOT / "data" / "processed" / "X_test.csv"

Y_TEST_PATH = ROOT / "data" / "processed" / "y_test.csv"

METRICS_PATH = ROOT / "data" / "processed" / "metrics.json"

SCORES_PATH = ROOT / "data" / "processed" / "risk_scores.csv"


# ---------------------------------------
# 2. FEATURE SELECTION
# ---------------------------------------

NUMERIC_FEATURES = [
    "applicant_income",
    "loan_amount",
    "credit_score",
    "debt_to_income",
    "previous_defaults",
    "loan_tenure"
]

CATEGORICAL_FEATURES = [
    "employment_status"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def train_model():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. "
            "Run python -m src.data_cleaning first."
        )

    df = pd.read_csv(DATA_PATH)

    # ---------------------------------------
    # 3. USE ONLY OBSERVED REPAYMENT OUTCOMES
    # ---------------------------------------

    model_df = df[
        (df["approval_status"] == "Approved")
        & (df["loan_default"].notna())
    ].copy()

    print("Total applications:", len(df))

    print("Applications used for ML:", len(model_df))

    X = model_df[FEATURES].copy()

    y = model_df["loan_default"].astype(int)

    application_ids = model_df["application_id"].copy()

    if y.nunique() != 2:
        raise ValueError(
            "The target variable must contain both classes: 0 and 1."
        )

    # ---------------------------------------
    # 4. TRAIN-TEST SPLIT
    # ---------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test,
        ids_train,
        ids_test
    ) = train_test_split(

        X,
        y,
        application_ids,

        test_size=0.25,

        random_state=42,

        stratify=y
    )

    # ---------------------------------------
    # 5. DATA PREPROCESSING
    # ---------------------------------------

    numeric_transformer = Pipeline(steps=[

        (
            "imputer",
            SimpleImputer(strategy="median")
        )

    ])

    categorical_transformer = Pipeline(steps=[

        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),

        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        )

    ])

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES
            ),

            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES
            )

        ],

        sparse_threshold=0.0

    )

    # ---------------------------------------
    # 6. RANDOM FOREST MODEL
    # ---------------------------------------

    classifier = RandomForestClassifier(

        n_estimators=200,

        max_depth=8,

        min_samples_leaf=10,

        random_state=42,

        n_jobs=-1

    )

    model = Pipeline(steps=[

        ("preprocessor", preprocessor),

        ("classifier", classifier)

    ])

    # ---------------------------------------
    # 7. TRAIN MODEL
    # ---------------------------------------

    print("\nTraining Random Forest model...")

    model.fit(
        X_train,
        y_train
    )

    # ---------------------------------------
    # 8. MODEL PREDICTIONS
    # ---------------------------------------

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    threshold = 0.50

    # ---------------------------------------
    # 9. MODEL EVALUATION
    # ---------------------------------------

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("ROC-AUC:", round(roc_auc, 3))

    print("PR-AUC:", round(pr_auc, 3))

    print("Precision:", round(precision, 3))

    print("Recall:", round(recall, 3))

    print("F1-score:", round(f1, 3))

    print("\nCONFUSION MATRIX")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    # ---------------------------------------
    # 10. SAVE MODEL AND TEST DATA
    # ---------------------------------------

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_PATH
    )

    X_test.to_csv(
        X_TEST_PATH,
        index=False
    )

    y_test.to_csv(
        Y_TEST_PATH,
        index=False
    )

    # ---------------------------------------
    # 11. SAVE EVALUATION METRICS
    # ---------------------------------------

    metrics = {

        "model": "Random Forest",

        "training_rows": int(len(X_train)),

        "testing_rows": int(len(X_test)),

        "threshold": threshold,

        "roc_auc": float(roc_auc),

        "pr_auc": float(pr_auc),

        "precision": float(precision),

        "recall": float(recall),

        "f1_score": float(f1)

    }

    with open(METRICS_PATH, "w") as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # ---------------------------------------
    # 12. CREATE OUT-OF-SAMPLE RISK SCORES
    # ---------------------------------------

    risk_band = np.select(

        [
            probabilities < 0.15,
            probabilities < 0.35
        ],

        [
            "Low",
            "Medium"
        ],

        default="High"

    )

    risk_scores = pd.DataFrame({

        "application_id": ids_test.values,

        "predicted_default_probability": probabilities,

        "risk_band": risk_band,

        "actual_loan_default": y_test.values

    })

    risk_scores.to_csv(
        SCORES_PATH,
        index=False
    )

    print("\nMODEL TRAINING COMPLETED")

    print("Model saved:", MODEL_PATH)

    print("Metrics saved:", METRICS_PATH)

    print("Risk scores saved:", SCORES_PATH)


if __name__ == "__main__":
    train_model()