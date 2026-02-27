

# Heart Disease Prediction with MLflow Experiment Tracking

## Overview

This project builds and compares multiple machine learning models to predict the presence of heart disease using the UCI Cleveland Heart Disease dataset. The workflow includes data preprocessing, exploratory analysis, model training, evaluation, and full experiment tracking using MLflow.

The goal is to demonstrate an end-to-end ML experimentation pipeline with reproducibility and model comparison.


## Key Features

* Data cleaning and preprocessing
* Exploratory data analysis (EDA) with visualizations
* Binary classification setup (disease vs no disease)
* Feature scaling using StandardScaler
* Train-test split with stratification
* Multiple model comparison:

  * Logistic Regression
  * Random Forest
  * Support Vector Machine (SVM)
* Performance evaluation using:

  * Accuracy
  * Precision
  * Recall
  * F1 Score
  * ROC-AUC
* MLflow experiment tracking
* MLflow UI exposure using ngrok


## Dataset

* Source: UCI Machine Learning Repository
* Dataset: Cleveland Heart Disease dataset
* Target: Presence of heart disease (binary classification)

The original multi-class target was converted into a binary label:

* 0 → No disease
* 1 → Presence of disease

Missing values were handled using median imputation.



## Tech Stack

* Python
* Scikit-learn
* XGBoost (imported but not primary comparison model)
* Pandas & NumPy
* Matplotlib & Seaborn
* MLflow
* Pyngrok



## Modeling Pipeline

1. Data loading from UCI repository
2. Missing value handling
3. Feature-target split
4. Stratified train-test split (80/20)
5. Feature scaling using StandardScaler
6. Model training
7. Performance evaluation
8. Experiment logging with MLflow

Each model logs:

* Hyperparameters
* Metrics
* Training time

Models are compared and ranked by F1-score.


## Evaluation Metrics

To ensure robust evaluation, especially in a medical prediction setting, the following metrics were used:

* Accuracy
* Precision
* Recall
* F1 Score (primary comparison metric)
* ROC-AUC

The best-performing model is selected based on F1 Score to balance precision and recall.

## MLflow Experiment Tracking

An MLflow experiment named:

```
heart-disease-prediction
```

is created to track:

* Model hyperparameters
* Metrics
* Training time
* Run history

You can launch the MLflow UI locally:

```bash
mlflow ui
```

Or expose it publicly using ngrok (as shown in the notebook).


## How to Run

1. Install dependencies:

```bash
pip install mlflow scikit-learn pandas matplotlib seaborn xgboost pyngrok
```

2. Run the notebook.

3. Launch MLflow UI:

```bash
mlflow ui
```

4. Open in browser:

```
http://localhost:5000
```


## What This Project Demonstrates

* Proper ML experimentation workflow
* Model comparison best practices
* Reproducible experiment tracking
* Structured evaluation for healthcare prediction tasks
* Practical use of MLflow in a real ML pipeline
