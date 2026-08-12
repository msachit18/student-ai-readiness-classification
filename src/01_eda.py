import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils import (
    AI_FEATURES,
    FIGURES_DIR,
    create_ai_readiness,
    load_data,
    print_section,
)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def main():
    #------------------------------------------------
    # 1. Load data
    #------------------------------------------------
    print_section("1. LOADING DATASET")

    df = load_data()

    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    #------------------------------------------------
    # 2. Sample records
    #------------------------------------------------
    print_section("2. FIRST 5 RECORDS")
    print(df.head())

    #------------------------------------------------
    # 3. Column names
    #------------------------------------------------
    print_section("3. COLUMN NAMES")

    for index, column in enumerate(df.columns, start=1):
        print(f"{index:02d}. {column}")

    #------------------------------------------------
    # 4. Data types
    #------------------------------------------------
    print_section("4. DATA TYPES")
    print(df.dtypes)

    #------------------------------------------------
    # 5. Dataset information
    #------------------------------------------------
    print_section("5. DATASET INFORMATION")
    df.info()

    #------------------------------------------------
    # 6. Duplicate records
    #------------------------------------------------
    print_section("6. DUPLICATE RECORDS")

    duplicate_count = df.duplicated().sum()
    print(f"Duplicate rows: {duplicate_count}")

    #------------------------------------------------
    # 7. Missing values
    #------------------------------------------------
    print_section("7. MISSING VALUES")

    missing_count = df.isnull().sum()
    missing_count = missing_count[missing_count > 0].sort_values(ascending=False)

    if missing_count.empty:
        print("No missing values found.")
    else:
        missing_percentage = df.isnull().mean() * 100

        missing_summary = pd.DataFrame(
            {
                "Missing Count": missing_count,
                "Missing Percentage": missing_percentage[
                    missing_count.index
                ].round(2),
            }
        )

        print(missing_summary)

    #------------------------------------------------
    # 8. Feature types
    #------------------------------------------------
    print_section("8. FEATURE TYPES")

    numerical_columns = (
        df.select_dtypes(include=np.number)
        .columns
        .tolist()
    )

    categorical_columns = (
        df.select_dtypes(include=["object", "category"])
        .columns
        .tolist()
    )

    print(f"Numerical columns: {len(numerical_columns)}")
    for column in numerical_columns:
        print(f"  - {column}")

    print()

    print(f"Categorical columns: {len(categorical_columns)}")
    for column in categorical_columns:
        print(f"  - {column}")

    #------------------------------------------------
    # 9. Numerical summary
    #------------------------------------------------
    print_section("9. NUMERICAL SUMMARY")
    print(df[numerical_columns].describe().T)

    #------------------------------------------------
    # 10. Original placement status
    #------------------------------------------------
    print_section("10. ORIGINAL PLACEMENT STATUS DISTRIBUTION")

    if "placement_status" in df.columns:
        placement_count = df["placement_status"].value_counts()
        placement_percentage = (
            df["placement_status"].value_counts(normalize=True) * 100
        )

        placement_summary = pd.DataFrame(
            {
                "Count": placement_count,
                "Percentage": placement_percentage.round(2),
            }
        )

        print(placement_summary)
    else:
        print("placement_status column not found.")

    #------------------------------------------------
    # 11. AI feature missing values
    #------------------------------------------------
    print_section("11. AI FEATURE MISSING VALUES")
    print(df[AI_FEATURES].isnull().sum())

    #------------------------------------------------
    # 12. AI feature summary
    #------------------------------------------------
    print_section("12. AI FEATURE SUMMARY")
    print(df[AI_FEATURES].describe().T)

    #------------------------------------------------
    # 13. AI feature correlation
    #------------------------------------------------
    print_section("13. AI FEATURE CORRELATION MATRIX")

    correlation_matrix = df[AI_FEATURES].corr()
    print(correlation_matrix)

    #------------------------------------------------
    # 14. Create AI Readiness target for EDA
    #------------------------------------------------
    print_section("14. AI READINESS TARGET CREATION")

    df_eda, lower_threshold, upper_threshold = create_ai_readiness(df)

    print(f"33rd percentile threshold: {lower_threshold:.2f}")
    print(f"66th percentile threshold: {upper_threshold:.2f}")

    #------------------------------------------------
    # 15. AI Readiness score summary
    #------------------------------------------------
    print_section("15. AI READINESS SCORE SUMMARY")
    print(df_eda["AI_readiness_score"].describe())

    #------------------------------------------------
    # 16. AI Readiness class distribution
    #------------------------------------------------
    print_section("16. AI READINESS CLASS DISTRIBUTION")

    class_order = ["Low", "Medium", "High"]

    readiness_count = (
        df_eda["AI_readiness"]
        .value_counts()
        .reindex(class_order)
    )

    readiness_percentage = (
        df_eda["AI_readiness"]
        .value_counts(normalize=True)
        .reindex(class_order)
        * 100
    )

    readiness_summary = pd.DataFrame(
        {
            "Count": readiness_count,
            "Percentage": readiness_percentage.round(2),
        }
    )

    print(readiness_summary)

    #------------------------------------------------
    # 17. Sample AI Readiness results
    #------------------------------------------------
    print_section("17. SAMPLE AI READINESS RESULTS")

    print(
        df_eda[
            [
                "AI_tool_usage_frequency",
                "prompt_engineering_skill",
                "AI_fear_score",
                "AI_readiness_score",
                "AI_readiness",
            ]
        ].head(10)
    )

    #------------------------------------------------
    # 18. Visualisations
    #------------------------------------------------
    print_section("18. GENERATING VISUALISATIONS")

    # AI feature histograms
    df[AI_FEATURES].hist(
        figsize=(12, 4),
        bins=20,
        edgecolor="black",
    )

    plt.suptitle("Distribution of AI-Related Features")
    plt.tight_layout()

    histogram_path = FIGURES_DIR / "ai_feature_distributions.png"
    plt.savefig(histogram_path, dpi=300, bbox_inches="tight")
    plt.show()

    # AI feature boxplot
    plt.figure(figsize=(10, 6))

    df[AI_FEATURES].boxplot()

    plt.title("Boxplot of AI-Related Features")
    plt.ylabel("Score")
    plt.xticks(rotation=15)
    plt.tight_layout()

    boxplot_path = FIGURES_DIR / "ai_feature_boxplot.png"
    plt.savefig(boxplot_path, dpi=300, bbox_inches="tight")
    plt.show()

    # AI Readiness score histogram
    plt.figure(figsize=(9, 6))

    plt.hist(
        df_eda["AI_readiness_score"],
        bins=30,
        edgecolor="black",
    )

    plt.axvline(
        lower_threshold,
        linestyle="--",
        label=f"33rd percentile: {lower_threshold:.2f}",
    )

    plt.axvline(
        upper_threshold,
        linestyle="--",
        label=f"66th percentile: {upper_threshold:.2f}",
    )

    plt.title("Distribution of AI Readiness Score")
    plt.xlabel("AI Readiness Score")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()

    score_path = FIGURES_DIR / "ai_readiness_score_distribution.png"
    plt.savefig(score_path, dpi=300, bbox_inches="tight")
    plt.show()

    # AI Readiness class distribution
    plt.figure(figsize=(8, 5))

    readiness_count.plot(kind="bar")

    plt.title("AI Readiness Class Distribution")
    plt.xlabel("AI Readiness Class")
    plt.ylabel("Number of Students")
    plt.xticks(rotation=0)
    plt.tight_layout()

    class_path = FIGURES_DIR / "ai_readiness_class_distribution.png"
    plt.savefig(class_path, dpi=300, bbox_inches="tight")
    plt.show()

    # Complete
    print_section("EDA COMPLETED")

    print("The original dataset was not modified.")
    print(f"Figures saved to: {FIGURES_DIR}")

#------------------------------------------------
# ENTRY POINT
#------------------------------------------------
if __name__ == "__main__":
    main()