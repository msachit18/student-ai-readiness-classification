# Student AI Readiness Classification

## 1. Problem Statement

The objective of this project is to build and evaluate multiple machine learning classification models to predict the **AI Readiness** of students.

The classification problem consists of three classes:

- Low
- Medium
- High

The AI Readiness target is derived from three AI-related attributes available in the dataset:

- `AI_tool_usage_frequency`
- `prompt_engineering_skill`
- `AI_fear_score`

The following five machine learning classification models are implemented and evaluated on the same dataset:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN) Classifier
4. Gaussian Naive Bayes Classifier
5. Random Forest Classifier (Ensemble)

The models are evaluated using Accuracy, AUC, Precision, Recall, F1 Score, and Matthews Correlation Coefficient (MCC).


## 2. Dataset Description

The project uses the **Student Placement and Career Success Dataset 2026**, obtained from Kaggle.

**Dataset Source:**  
https://www.kaggle.com/datasets/shambhurajejagadale/student-placement-and-career-success-dataset-2026

The dataset contains:

- **25,000 records**
- **44 original attributes**
- Academic, technical, behavioural, lifestyle, placement, and AI-related information

For this project, an `AI_readiness` target variable was derived using:

- `AI_tool_usage_frequency`
- `prompt_engineering_skill`
- `AI_fear_score`

Students are classified into three AI Readiness categories:

| AI Readiness Class | Number of Records |
|---|---:|
| Low | 8,342 |
| Medium | 8,211 |
| High | 8,447 |

The three attributes used to derive the target variable are excluded from the model input features to prevent target leakage.


## 3. GitHub Repository Link

https://github.com/msachit18/student-ai-readiness-classification


## 4. Models Used

Five machine learning classification models were trained and evaluated on the same training and test datasets.

The evaluation results on the test dataset are shown below:

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.4194 | 0.5857 | 0.4015 | 0.4173 | 0.3869 | 0.1337 |
| Decision Tree | 0.3622 | 0.5216 | 0.3620 | 0.3621 | 0.3620 | 0.0433 |
| KNN | 0.3460 | 0.5120 | 0.3410 | 0.3447 | 0.3350 | 0.0176 |
| Naive Bayes | 0.4054 | 0.5701 | 0.3892 | 0.4034 | 0.3737 | 0.1120 |
| Random Forest (Ensemble) | 0.3998 | 0.5691 | 0.3918 | 0.3985 | 0.3894 | 0.0999 |


## 5. Observations

| ML Model Name | Observation about Model Performance |
|---|---|
| **Logistic Regression** | Logistic Regression achieved the highest Accuracy (0.4194), AUC (0.5857), Precision (0.4015), Recall (0.4173), and MCC (0.1337) among all evaluated models. It also achieved the second-highest F1 Score (0.3869), indicating the strongest overall performance across the majority of evaluation metrics. |
| **Decision Tree** | Decision Tree achieved an Accuracy of 0.3622 and an F1 Score of 0.3620. Its lower AUC (0.5216) and MCC (0.0433) indicate that its ability to distinguish between the three AI Readiness classes was limited compared with Logistic Regression, Naive Bayes, and Random Forest. |
| **KNN** | KNN produced the lowest overall performance, with an Accuracy of 0.3460, F1 Score of 0.3350, and MCC of 0.0176. Its AUC of 0.5120 is also close to the level expected from weak class discrimination. |
| **Naive Bayes** | Naive Bayes achieved an Accuracy of 0.4054 and an F1 Score of 0.3737. It performed better than Decision Tree and KNN on most evaluation metrics and obtained the second-highest MCC (0.1120). |
| **Random Forest (Ensemble)** | Random Forest achieved the highest F1 Score (0.3894) among the five models. Its Accuracy was 0.3998 and AUC was 0.5691. Although it achieved the best F1 Score, Logistic Regression performed better on Accuracy, AUC, Precision, Recall, and MCC. |


### Overall Winner for the Dataset

**Logistic Regression** is considered the overall winner for this dataset.

Although Random Forest achieved the highest F1 Score (0.3894), Logistic Regression achieved the best results on five of the six evaluation metrics:

- Highest Accuracy: **0.4194**
- Highest AUC: **0.5857**
- Highest Precision: **0.4015**
- Highest Recall: **0.4173**
- Second-highest F1 Score: **0.3869**
- Highest MCC: **0.1337**

Therefore, considering the evaluation metrics collectively, Logistic Regression provides the strongest overall performance for predicting student AI Readiness.