import copy

import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from utils import (
    MODELS_DIR,
    RANDOM_STATE,
    build_preprocessor,
    identify_feature_types,
    load_train_data,
    print_section,
)

# ------------------------------------------------
# MODEL DEFINITIONS
# ------------------------------------------------
def get_models():
    """
    Return all classification models required by the assignment.
    """
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),

        "decision_tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),

        "knn": KNeighborsClassifier(),

        "naive_bayes": GaussianNB(),

        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

# ------------------------------------------------
# TRAIN MODELS
# ------------------------------------------------
def train_models():
    """
    Train and save all five required ML models.

    Each saved .pkl file contains:
        preprocessing pipeline + classifier
    """

    # Load generated training dataset
    train_df = load_train_data()

    # Separate features and target
    y_train = train_df["AI_readiness"]
    X_train = train_df.drop(columns=["AI_readiness"])

    print(f"Training records : {X_train.shape[0]}")
    print(f"Training features: {X_train.shape[1]}")

    # Identify numerical and categorical features
    numerical_features, categorical_features = (
        identify_feature_types(X_train)
    )

    # Build preprocessing pipeline
    preprocessor = build_preprocessor(
        numerical_features,
        categorical_features,
    )

    # Ensure models directory exists
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    models = get_models()
    trained_models = {}

    for model_name, classifier in models.items():
        print_section(
            f"TRAINING: {model_name.replace('_', ' ').upper()}"
        )

        # Each model gets its own independent preprocessing pipeline
        model_pipeline = Pipeline(
            steps=[
                ("preprocessor", copy.deepcopy(preprocessor)),
                ("classifier", classifier),
            ]
        )

        # Train complete pipeline
        model_pipeline.fit(
            X_train,
            y_train,
        )

        # Save complete pipeline
        model_path = MODELS_DIR / f"{model_name}.pkl"

        joblib.dump(
            model_pipeline,
            model_path,
        )

        trained_models[model_name] = model_pipeline

        print("Training completed.")
        print(f"Saved to: {model_path}")

    return trained_models

# ------------------------------------------------
# MAIN
# ------------------------------------------------
def main():

    print_section("MODEL TRAINING STARTED")

    trained_models = train_models()

    print_section("MODEL TRAINING COMPLETED")
    print(f"Total models trained: {len(trained_models)}")
    print("\nSaved models:")

    for model_name in trained_models:
        print(f"  - {model_name}.pkl")

# ------------------------------------------------
# ENTRY POINT
# ------------------------------------------------
if __name__ == "__main__":
    main()