import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ------------------------------------------------
# PROJECT PATHS
# ------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

# Allow app.py to import utils.py from src/
sys.path.insert(0, str(SRC_DIR))
from utils import MODELS_DIR

# ----------------------------------------------------
# PAGE CONFIGURATION
# ----------------------------------------------------
st.set_page_config(
    page_title="AI Readiness Classification",
    page_icon="🤖",
    layout="wide",
)

# ----------------------------------------------------
# MODEL DISPLAY NAMES
# ----------------------------------------------------
MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "knn": "K-Nearest Neighbors (KNN)",
    "naive_bayes": "Naive Bayes",
    "random_forest": "Random Forest",
}

# ----------------------------------------------------
# LOAD AVAILABLE MODELS
# ----------------------------------------------------
def get_available_models():
    """
    Find all trained .pkl model pipelines in the models folder.
    """
    model_files = sorted(MODELS_DIR.glob("*.pkl"))

    models = {}

    for model_file in model_files:
        model_name = model_file.stem

        display_name = MODEL_DISPLAY_NAMES.get(
            model_name,
            model_name.replace("_", " ").title(),
        )

        models[display_name] = model_file

    return models

# ----------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------
@st.cache_resource
def load_model(model_path):
    """
    Load a trained preprocessing + classifier pipeline.
    """
    return joblib.load(model_path)

# ----------------------------------------------------
# CALCULATE METRICS
# ----------------------------------------------------
def calculate_metrics(model, X_test, y_test):
    """
    Calculate all evaluation metrics required by the assignment.

    Precision, Recall and F1 use macro averaging.

    AUC uses multiclass One-vs-Rest macro averaging.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    classes = model.named_steps["classifier"].classes_

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),

        "AUC": roc_auc_score(
            y_test,
            y_proba,
            multi_class="ovr",
            average="macro",
            labels=classes,
        ),

        "Precision": precision_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "Recall": recall_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "F1": f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "MCC": matthews_corrcoef(
            y_test,
            y_pred,
        ),
    }

    return metrics, y_pred

# ----------------------------------------------------
# MAIN APPLICATION
# ----------------------------------------------------
def main():
    # ------------------------------------------------
    # HEADER
    # ------------------------------------------------

    st.title("🤖 Student AI Readiness Classification")

    st.write(
        """
        This application evaluates trained machine learning models
        for predicting student **AI Readiness** as **Low**,
        **Medium**, or **High**.
        """
    )

    st.write(
        """
        Upload the provided `test_data.csv` file and select a
        classification model to view its performance.
        """
    )

    # ------------------------------------------------
    # CHECK AVAILABLE MODELS
    # ------------------------------------------------
    available_models = get_available_models()

    if not available_models:
        st.error(
            "No trained model files were found in the models folder. "
            "Run `03_train_models.py` first."
        )
        st.stop()

    # ------------------------------------------------
    # SIDEBAR - MODEL SELECTION
    # ------------------------------------------------
    st.sidebar.header("Model Selection")

    selected_model_name = st.sidebar.selectbox(
        "Select Classification Model",
        options=list(available_models.keys()),
    )

    selected_model_path = available_models[
        selected_model_name
    ]

    model = load_model(
        selected_model_path
    )

    # ------------------------------------------------
    # FILE UPLOAD
    # ------------------------------------------------
    st.header("1. Upload Test Dataset")

    uploaded_file = st.file_uploader(
        "Upload test_data.csv",
        type=["csv"],
    )

    if uploaded_file is None:
        st.info(
            "Upload the generated `data/test_data.csv` file "
            "to begin model evaluation."
        )
        st.stop()

    # ------------------------------------------------
    # READ UPLOADED DATA
    # ------------------------------------------------
    try:
        test_df = pd.read_csv(
            uploaded_file
        )

    except Exception as error:
        st.error(
            f"Unable to read the CSV file: {error}"
        )
        st.stop()


    st.success(
        "Test dataset uploaded successfully."
    )

    st.write(
        f"Rows: **{test_df.shape[0]}**"
    )

    st.write(
        f"Columns: **{test_df.shape[1]}**"
    )

    # ------------------------------------------------
    # DATASET PREVIEW
    # ------------------------------------------------
    st.subheader("Dataset Preview")

    st.dataframe(
        test_df.head(10),
        use_container_width=True,
    )

    # ------------------------------------------------
    # VALIDATE TARGET COLUMN
    # ------------------------------------------------
    if "AI_readiness" not in test_df.columns:
        st.error(
            "The uploaded test dataset must contain "
            "the `AI_readiness` target column."
        )
        st.stop()

    # ------------------------------------------------
    # SEPARATE FEATURES AND TARGET
    # ------------------------------------------------
    y_test = test_df["AI_readiness"].copy()

    X_test = test_df.drop(
        columns=["AI_readiness"]
    )

    # ------------------------------------------------
    # MODEL INFORMATION
    # ------------------------------------------------
    st.header("2. Model Evaluation")

    st.write(
        f"Selected Model: **{selected_model_name}**"
    )

    st.write(
        f"Testing Records: **{X_test.shape[0]}**"
    )

    st.write(
        f"Input Features: **{X_test.shape[1]}**"
    )

    # ------------------------------------------------
    # PREDICTION + METRICS
    # ------------------------------------------------
    try:
        metrics, y_pred = calculate_metrics(
            model,
            X_test,
            y_test,
        )

    except Exception as error:
        st.error(
            f"Model evaluation failed: {error}"
        )
        st.stop()

    # ------------------------------------------------
    # EVALUATION METRICS
    # ------------------------------------------------
    st.subheader("Evaluation Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{metrics['Accuracy']:.4f}",
    )

    col2.metric(
        "AUC",
        f"{metrics['AUC']:.4f}",
    )

    col3.metric(
        "Precision",
        f"{metrics['Precision']:.4f}",
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Recall",
        f"{metrics['Recall']:.4f}",
    )

    col5.metric(
        "F1 Score",
        f"{metrics['F1']:.4f}",
    )

    col6.metric(
        "MCC",
        f"{metrics['MCC']:.4f}",
    )

    # ------------------------------------------------
    # CONFUSION MATRIX
    # ------------------------------------------------
    st.header("3. Confusion Matrix")

    class_labels = [
        "Low",
        "Medium",
        "High",
    ]

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=class_labels,
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_labels,
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )

    ax.set_title(
        f"{selected_model_name} - Confusion Matrix"
    )

    st.pyplot(fig)

    plt.close(fig)

    # ------------------------------------------------
    # CLASSIFICATION REPORT
    # ------------------------------------------------
    st.header("4. Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        labels=class_labels,
        output_dict=True,
        zero_division=0,
    )

    report_df = (
        pd.DataFrame(report)
        .transpose()
        .round(4)
    )

    st.dataframe(
        report_df,
        use_container_width=True,
    )

    # ------------------------------------------------
    # PREDICTION RESULTS
    # ------------------------------------------------
    st.header("5. Prediction Results")

    results_df = test_df.copy()

    results_df[
        "Predicted_AI_Readiness"
    ] = y_pred


    # Actual vs predicted preview
    st.subheader("Actual vs Predicted")

    comparison_df = results_df[
        [
            "AI_readiness",
            "Predicted_AI_Readiness",
        ]
    ].copy()

    comparison_df = comparison_df.rename(
        columns={
            "AI_readiness":
                "Actual_AI_Readiness"
        }
    )

    st.dataframe(
        comparison_df.head(100),
        use_container_width=True,
    )

    # ------------------------------------------------
    # PREDICTION SUMMARY
    # ------------------------------------------------
    st.subheader("Prediction Summary")

    prediction_summary = (
        pd.Series(
            y_pred,
            name="Predicted_AI_Readiness",
        )
        .value_counts()
        .reindex(
            class_labels,
            fill_value=0,
        )
        .rename_axis(
            "AI Readiness"
        )
        .reset_index(
            name="Predicted Students"
        )
    )

    st.dataframe(
        prediction_summary,
        use_container_width=True,
    )

    # ------------------------------------------------
    # DOWNLOAD RESULTS
    # ------------------------------------------------
    st.subheader("Download Results")

    prediction_csv = results_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Prediction Results",
        data=prediction_csv,
        file_name="ai_readiness_predictions.csv",
        mime="text/csv",
    )

# ----------------------------------------------------
# ENTRY POINT
# ----------------------------------------------------
if __name__ == "__main__":
    main()