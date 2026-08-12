# Student AI Readiness Classification using Machine Learning

## Project Overview

This project predicts the AI Readiness level of students using Machine Learning classification algorithms.

The AI Readiness target is derived using three AI-related attributes from the dataset:

- AI Tool Usage Frequency
- Prompt Engineering Skill
- AI Fear Score

Students are classified into one of three categories:

- Low
- Medium
- High

Five machine learning models are trained, evaluated, and compared to identify the best-performing classifier.

---

## Dataset

Dataset Name:
Student Placement and Career Success Dataset 2026

Dataset Source:
https://www.kaggle.com/datasets/shambhurajejagadale/student-placement-and-career-success-dataset-2026

Dataset Size:
- Records : 25,000
- Features : 44

---

## Objective

The objective of this project is to:

- Perform Exploratory Data Analysis (EDA)
- Preprocess the dataset
- Create an AI Readiness target
- Train multiple machine learning classification models
- Compare model performance
- Deploy the best model using Streamlit

---

## Project Structure

```text
ML-Assignment/
│
├── data/
│   ├── student_placement_dataset.csv
│   ├── train_data.csv
│   └── test_data.csv
│
├── models/
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── knn.pkl
│   ├── naive_bayes.pkl
│   └── random_forest.pkl
│
├── outputs/
│   ├── model_comparison.csv
│   └── confusion_matrices/
│
├── src/
│   ├── utils.py
│   ├── 01_eda.py
│   ├── 02_preprocessing.py
│   ├── 03_train_models.py
│   └── 04_evaluate_models.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Install the required Python packages.

```bash
python -m pip install -r requirements.txt
```

---

## Execution Sequence

Execute the project in the following order.

```bash
python src/01_eda.py
python src/02_preprocessing.py
python src/03_train_models.py
python src/04_evaluate_models.py
python -m streamlit run app.py
```

---

## Machine Learning Models

The following classification models are implemented:

- Logistic Regression
- Decision Tree
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Random Forest

---

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

---

## Streamlit Application

The Streamlit application allows users to:

- Upload the generated `test_data.csv`
- Select a trained classification model
- View evaluation metrics
- View the confusion matrix
- View the classification report
- Compare actual and predicted AI Readiness
- Download prediction results

---

## Results

The Random Forest model achieved the highest Macro F1 Score and was selected as the best-performing model.

| Metric | Value |
|---------|-------|
| Accuracy | 0.3998 |
| AUC | 0.5691 |
| Precision | 0.3918 |
| Recall | 0.3985 |
| F1 Score | 0.3894 |
| MCC | 0.0999 |

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

---

## Author

Sachit Mahale
