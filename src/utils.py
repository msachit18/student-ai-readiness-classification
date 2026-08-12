import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

#------------------------------------------------
# PROJECT PATHS
#------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (BASE_DIR / "data" / "student_placement_career_success_dataset.csv")
TRAIN_DATA_PATH = DATA_PATH.parent / "train_data.csv"
TEST_DATA_PATH = DATA_PATH.parent / "test_data.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = BASE_DIR / "models"

#------------------------------------------------
# COMMON CONFIGURATION
#------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20

#------------------------------------------------
# AI READINESS CONFIGURATION
#------------------------------------------------
AI_FEATURES = [
    "AI_tool_usage_frequency",
    "prompt_engineering_skill",
    "AI_fear_score",
]

USAGE_WEIGHT = 0.40
PROMPT_WEIGHT = 0.40
FEAR_WEIGHT = 0.20

#------------------------------------------------
# MODEL FEATURE EXCLUSIONS
#------------------------------------------------
DROP_COLUMNS = [
    # Identifier
    "student_id",

    # Original placement target
    "placement_status",

    # Post-placement information
    "company_type",
    "work_mode",
    "salary_lpa",
    "interview_rounds_cleared",
    "offer_count",
    "joining_delay_months",
    "layoffs_risk_score",

    # Features used to construct AI Readiness
    "AI_tool_usage_frequency",
    "prompt_engineering_skill",
    "AI_fear_score",

    # Directly derived score
    "AI_readiness_score",
]

#------------------------------------------------
# COMMON HELPER FUNCTIONS
#------------------------------------------------
def print_section(title):
    """
    Print a formatted section heading.
    """

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def load_data():
    """
    Load the original dataset.

    Returns:
        pandas.DataFrame
    """
    return pd.read_csv(DATA_PATH)

def save_train_test_data(train_df, test_df):
    """
    Save the train and test datasets.
    """
    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)

    print(f"Training dataset saved to: {TRAIN_DATA_PATH}")
    print(f"Testing dataset saved to : {TEST_DATA_PATH}")

def load_train_data():
    """
    Load the training dataset.
    """
    return pd.read_csv(TRAIN_DATA_PATH)

def load_test_data():
    """
    Load the testing dataset.
    """
    return pd.read_csv(TEST_DATA_PATH)

def identify_feature_types(X):
    numerical_features = X.select_dtypes(include=["number"]).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["str", "category"]
    ).columns.tolist()

    return numerical_features, categorical_features

def build_preprocessor(numerical_features, categorical_features):
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

#------------------------------------------------
# AI READINESS TARGET CREATION
#------------------------------------------------
def create_ai_readiness(df, lower_threshold=None, upper_threshold=None):
    """
    Create AI Readiness score and classification labels.

    AI Readiness Score:
        40% AI Tool Usage
        40% Prompt Engineering Skill
        20% inverse AI Fear Score

    If thresholds are not supplied, they are calculated using
    the 33rd and 66th percentiles.

    If thresholds are supplied, those same thresholds are reused.
    This ensures consistency when evaluating new/test data.

    Returns:
        df_copy
        lower_threshold
        upper_threshold
    """
    df_copy = df.copy()

    df_copy["AI_readiness_score"] = (
        USAGE_WEIGHT * df_copy["AI_tool_usage_frequency"]
        + PROMPT_WEIGHT * df_copy["prompt_engineering_skill"]
        + FEAR_WEIGHT * (100 - df_copy["AI_fear_score"])
    )

    if lower_threshold is None:
        lower_threshold = df_copy["AI_readiness_score"].quantile(0.33)

    if upper_threshold is None:
        upper_threshold = df_copy["AI_readiness_score"].quantile(0.66)

    df_copy["AI_readiness"] = pd.cut(
        df_copy["AI_readiness_score"],
        bins=[-np.inf, lower_threshold, upper_threshold, np.inf],
        labels=["Low", "Medium", "High"],
    )

    return df_copy, lower_threshold, upper_threshold