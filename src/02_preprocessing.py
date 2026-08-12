import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import (
    DROP_COLUMNS,
    RANDOM_STATE,
    TEST_SIZE,
    create_ai_readiness,
    load_data,
    print_section,
    save_train_test_data,
)

def prepare_features_and_target(df):
    """
    Create the AI Readiness target and separate features from target.
    """
    df, lower_threshold, upper_threshold = create_ai_readiness(df)

    y = df["AI_readiness"].copy()
    X = df.drop(columns=DROP_COLUMNS + ["AI_readiness"])

    return X, y, lower_threshold, upper_threshold

def identify_feature_types(X):
    """
    Identify numerical and categorical input features.
    """
    numerical_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["str", "category"]
    ).columns.tolist()

    return numerical_features, categorical_features

def build_preprocessor(numerical_features, categorical_features):
    """
    Build preprocessing pipeline.

    Numerical:
        - Median imputation
        - Standard scaling

    Categorical:
        - Most frequent imputation
        - One-hot encoding
    """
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

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor

def split_data(X, y):
    """
    Split data into stratified training and test sets.
    """
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

def create_train_test_datasets(X_train, X_test, y_train, y_test):
    """
    Recombine features and target before saving the train/test CSV files.
    """
    train_df = X_train.copy()
    train_df["AI_readiness"] = y_train

    test_df = X_test.copy()
    test_df["AI_readiness"] = y_test

    return train_df, test_df

def main():
    #------------------------------------------------
    # 1. Load original dataset
    #------------------------------------------------
    print_section("1. LOADING ORIGINAL DATASET")

    df = load_data()

    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    #------------------------------------------------
    # 2. Create features and target
    #------------------------------------------------
    print_section("2. CREATING AI READINESS TARGET")

    X, y, lower_threshold, upper_threshold = prepare_features_and_target(df)

    print(f"Low / Medium threshold : {lower_threshold:.2f}")
    print(f"Medium / High threshold: {upper_threshold:.2f}")
    print(f"Model input features   : {X.shape[1]}")

    #------------------------------------------------
    # 3. Identify feature types
    #------------------------------------------------
    print_section("3. FEATURES TYPES")

    numerical_features, categorical_features = identify_feature_types(X)

    print(f"Numerical features   : {len(numerical_features)}")
    print(f"Categorical features : {len(categorical_features)}")

    print("\nNumerical:")
    for column in numerical_features:
        print(f"  - {column}")

    print("\nCategorical:")
    for column in categorical_features:
        print(f"  - {column}")

    #------------------------------------------------
    # 4. Missing values before preprocessing
    #------------------------------------------------
    print_section("4. MISSING VALUES BEFORE PREPROCESSING")

    missing_values = X.isnull().sum()
    missing_values = missing_values[missing_values > 0]

    if missing_values.empty:
        print("No missing values found.")
    else:
        print(missing_values.sort_values(ascending=False))

    #------------------------------------------------
    # 5. Train / test split
    #------------------------------------------------
    print_section("5. TRAIN / TEST SPLIT")

    X_train, X_test, y_train, y_test = split_data(X, y)

    print(f"Training records : {X_train.shape[0]}")
    print(f"Testing records  : {X_test.shape[0]}")

    #------------------------------------------------
    # 6. Target distribution
    #------------------------------------------------
    print_section("6. TRAINING TARGET DISTRIBUTION")

    class_order = ["Low", "Medium", "High"]

    train_distribution = y_train.value_counts().reindex(class_order)
    train_percentage = (
        y_train.value_counts(normalize=True).reindex(class_order) * 100
    )

    print(train_distribution)
    print()
    print(train_percentage.round(2))

    #------------------------------------------------
    # 7. Test target distribution
    #------------------------------------------------
    print_section("7. TEST TARGET DISTRIBUTION")

    test_distribution = y_test.value_counts().reindex(class_order)
    test_percentage = (
        y_test.value_counts(normalize=True).reindex(class_order) * 100
    )

    print(test_distribution)
    print()
    print(test_percentage.round(2))

    #------------------------------------------------
    # 8. Create and save train/test CSV files
    #------------------------------------------------
    print_section("8. SAVING TRAIN AND TEST DATA")

    train_df, test_df = create_train_test_datasets(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    save_train_test_data(
        train_df,
        test_df,
    )

    print(f"train_data.csv shape : {train_df.shape}")
    print(f"test_data.csv shape  : {test_df.shape}")

    #------------------------------------------------
    # 9. Fit preprocessor
    #------------------------------------------------
    print_section("9. VALIDATING PREPROCESSING PIPELINE")

    preprocessor = build_preprocessor(
        numerical_features,
        categorical_features,
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("Preprocessor fitted successfully.")
    print(f"Processed training shape: {X_train_processed.shape}")
    print(f"Processed testing shape : {X_test_processed.shape}")

    #------------------------------------------------
    # 10. Validate processed data
    #------------------------------------------------
    print_section("10. VALIDATING PROCESSED DATA")

    train_missing = pd.isna(X_train_processed).sum()
    test_missing = pd.isna(X_test_processed).sum()

    print(f"Missing values in processed training data: {train_missing}")
    print(f"Missing values in processed test data    : {test_missing}")

    #------------------------------------------------
    # 11. Final feature count
    #------------------------------------------------
    print_section("11. FINAL FEATURE COUNT")

    feature_names = preprocessor.get_feature_names_out()

    print(f"Original input features : {X_train.shape[1]}")
    print(f"Features after encoding : {len(feature_names)}")

    #------------------------------------------------
    # Complete
    #------------------------------------------------
    print_section("PREPROCESSING COMPLETED")
    print("The original CSV file was not modified.")
    print("train_data.csv and test_data.csv were generated successfully.")

#------------------------------------------------
# ENTRY POINT
#------------------------------------------------
if __name__ == "__main__":
    main()