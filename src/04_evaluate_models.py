import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from utils import (
    MODELS_DIR,
    OUTPUT_DIR,
    load_test_data,
    print_section,
)

#------------------------------------------------
# PATHS
#------------------------------------------------
CONFUSION_MATRIX_DIR = OUTPUT_DIR / "confusion_matrices"
COMPARISON_FILE = OUTPUT_DIR / "model_comparison.csv"

CONFUSION_MATRIX_DIR.mkdir(parents=True, exist_ok=True)

#------------------------------------------------
# LOAD SAVED MODELS
#------------------------------------------------
def load_models():
    """
    Load all trained .pkl model pipelines from the models folder.
    """
    model_files = sorted(MODELS_DIR.glob("*.pkl"))

    if not model_files:
        raise FileNotFoundError(
            "No trained model files were found. "
            "Run 03_train_models.py first."
        )

    models = {}

    for model_file in model_files:
        model_name = model_file.stem
        models[model_name] = joblib.load(model_file)

    return models

#------------------------------------------------
# CALCULATE METRICS
#------------------------------------------------
def calculate_metrics(model, X_test, y_test):
    """
    Calculate all evaluation metrics required by the assignment.

    Precision, Recall and F1 use macro averaging so that each
    AI Readiness class contributes equally.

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
        "MCC": matthews_corrcoef(y_test, y_pred),
    }

    return metrics, y_pred

#------------------------------------------------
# CONFUSION MATRIX
#------------------------------------------------
def save_confusion_matrix(model_name, y_test, y_pred):
    """
    Generate and save the confusion matrix for a model.
    """
    display_name = model_name.replace("_", " ").title()

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=["Low", "Medium", "High"],
        display_labels=["Low", "Medium", "High"],
        cmap="Blues",
    )

    plt.title(f"{display_name} - Confusion Matrix")
    plt.tight_layout()

    output_path = (
        CONFUSION_MATRIX_DIR
        / f"{model_name}_confusion_matrix.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

#------------------------------------------------
# EVALUATE MODELS
#------------------------------------------------
def evaluate_models():
    """
    Load the saved models and evaluate them on the test dataset.
    """
    # Load held-out test dataset
    test_df = load_test_data()

    # Separate features and target
    y_test = test_df["AI_readiness"]
    X_test = test_df.drop(columns=["AI_readiness"])

    print(f"Testing records : {X_test.shape[0]}")
    print(f"Testing features: {X_test.shape[1]}")

    # Load trained model pipelines
    models = load_models()

    results = []

    for model_name, model in models.items():
        display_name = model_name.replace("_", " ").title()

        print_section(f"EVALUATING: {display_name.upper()}")

        metrics, y_pred = calculate_metrics(
            model,
            X_test,
            y_test,
        )

        results.append(
            {
                "ML Model Name": display_name,
                **metrics,
            }
        )

        save_confusion_matrix(
            model_name,
            y_test,
            y_pred,
        )

        print(f"Accuracy  : {metrics['Accuracy']:.4f}")
        print(f"AUC       : {metrics['AUC']:.4f}")
        print(f"Precision : {metrics['Precision']:.4f}")
        print(f"Recall    : {metrics['Recall']:.4f}")
        print(f"F1        : {metrics['F1']:.4f}")
        print(f"MCC       : {metrics['MCC']:.4f}")

    return pd.DataFrame(results)

#------------------------------------------------
# MAIN
#------------------------------------------------
def main():
    print_section("MODEL EVALUATION STARTED")

    results_df = evaluate_models()

    # Sort models by F1 score
    results_df = results_df.sort_values(
        by="F1",
        ascending=False,
    ).reset_index(drop=True)

    # Save complete results
    results_df.to_csv(
        COMPARISON_FILE,
        index=False,
    )

    # Display comparison table
    print_section("MODEL COMPARISON")

    display_df = results_df.copy()

    metric_columns = [
        "Accuracy",
        "AUC",
        "Precision",
        "Recall",
        "F1",
        "MCC",
    ]

    display_df[metric_columns] = (
        display_df[metric_columns].round(4)
    )

    print(
        display_df.to_string(index=False)
    )

    # Identify overall winner
    best_model = results_df.iloc[0]

    print_section("OVERALL WINNER")

    print(
        f"Best Model : "
        f"{best_model['ML Model Name']}"
    )

    print(
        f"F1 Score   : "
        f"{best_model['F1']:.4f}"
    )

    print(
        f"Accuracy   : "
        f"{best_model['Accuracy']:.4f}"
    )

    print(
        f"AUC        : "
        f"{best_model['AUC']:.4f}"
    )

    print(
        f"MCC        : "
        f"{best_model['MCC']:.4f}"
    )

    print_section("MODEL EVALUATION COMPLETED")

    print(
        f"Comparison table saved to: "
        f"{COMPARISON_FILE}"
    )

    print(
        f"Confusion matrices saved to: "
        f"{CONFUSION_MATRIX_DIR}"
    )

#------------------------------------------------
# ENTRY POINT
#------------------------------------------------
if __name__ == "__main__":
    main()