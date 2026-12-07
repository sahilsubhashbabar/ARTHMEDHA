import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "data" / "processed" / "risk_model.pkl"

X_TEST_PATH = ROOT / "data" / "processed" / "X_test.csv"

OUTPUT_PATH = ROOT / "reports" / "shap_summary.png"


def generate_shap_explanation():

    model = joblib.load(MODEL_PATH)

    X_test = pd.read_csv(X_TEST_PATH)

    # Extract preprocessing and classifier
    preprocessor = model.named_steps["preprocessor"]

    classifier = model.named_steps["classifier"]

    # Transform test data
    X_transformed = preprocessor.transform(X_test)

    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()

    X_transformed = pd.DataFrame(
        X_transformed,
        columns=feature_names
    )

    # Create SHAP explainer
    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(
        X_transformed
    )

    # Handle different SHAP output formats
    if isinstance(shap_values, list):

        shap_values = shap_values[1]

    elif hasattr(shap_values, "values"):

        shap_values = shap_values.values

    if shap_values.ndim == 3:

        shap_values = shap_values[:, :, 1]

    # Create reports directory
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Generate SHAP summary plot
    shap.summary_plot(
        shap_values,
        X_transformed,
        show=False,
        max_display=15
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("SHAP explanation completed!")

    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    generate_shap_explanation()