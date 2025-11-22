# Machine Learning Project: Predicting Airbnb Review Scores (Value) with a Full Regression Pipeline

## Overview
This project defines and solves a complete machine learning problem using the Airbnb NYC listings dataset. I selected a continuous target variable — the `review_scores_value` rating — and built a full regression pipeline that includes data cleaning, exploratory analysis, feature engineering, model selection, hyperparameter tuning, and performance evaluation.

The goal of the project was not only to train a model, but to demonstrate the full ML lifecycle: defining an ML problem, preparing the dataset, planning the modeling strategy, executing multiple regression approaches, and justifying the final model choice.

## Objectives
By the end of this project, I:

- Selected and justified an ML problem appropriate for the dataset
- Built a DataFrame from the Airbnb listings dataset and cleaned it for modeling
- Performed exploratory data analysis to understand relationships and identify outliers
- Engineered features and prepared the label with winsorization to handle extreme values
- Split data into training and testing sets
- Trained and compared several regression models:
  - Linear Regression
  - Random Forest Regressor
  - Gradient Boosting Regressor
- Tuned the Gradient Boosting model using `GridSearchCV`
- Evaluated model performance with RMSE and R²
- Selected the best-performing model and interpreted its results

## Problem Statement
Predict the Airbnb listing’s `review_scores_value` score using host attributes, listing features, and other review-related predictors.

This is a **supervised regression problem** with a continuous numeric label.

## Project Steps

### 1. Data Selection and ML Problem Definition
- Chose the Airbnb NYC listings dataset because it contains enough quantitative and categorical feature diversity.
- Selected **`review_scores_value`** as the target variable.
- Identified an initial feature list, then refined it after exploratory analysis.
- Defined the goal: build a regression model that predicts how guests perceive the *value* of a listing.

### 2. Data Understanding and Preparation
- Loaded the dataset into a DataFrame.
- Performed exploratory analysis:
  - Examined distributions
  - Identified correlated features
  - Managed missing values
- Winsorized the target variable (`review_scores_value`) to reduce the impact of extreme outlier ratings.
- Renamed the processed label to `label_review_scores_value`.
- Finalized the feature set based on correlation insights, data quality, and interpretability.

### 3. Project Planning
- Determined which preprocessing steps were necessary (winsorization, renaming, feature refinement).
- Chose three model families to compare:
  - A baseline linear model (for interpretability)
  - An ensemble bagging model (Random Forest)
  - A boosting model (Gradient Boosting), expected to perform best on tabular data.

### 4. Implementation
- Split data into feature matrix `X` and label `y`.
- Used `train_test_split` to create training and test sets.
- Trained three models:
  - **Linear Regression**  
  - **RandomForestRegressor (n_estimators=300)**  
  - **GradientBoostingRegressor (n_estimators=300)**
- Ran predictions for each model.
- Calculated RMSE and R² for evaluation.
- Visualized performance using bar charts comparing model metrics.

### 5. Model Selection and Tuning
- Performed a grid search on the Gradient Boosting model to tune hyperparameters such as learning rate, maximum depth, and number of estimators.
- Selected the best model based on cross-validated RMSE.
- Evaluated the final tuned model on test data and interpreted the results.

### 6. Results and Interpretation
- Reported RMSE and R² for all models.
- Observed that boosted tree–based models performed best, as expected for structured/tabular data.
- Gradient Boosting (after tuning) achieved the strongest generalization performance.
- Noted limitations arising from subjective Airbnb review behaviors and inconsistencies in rating patterns.

## Tech Stack
- Python  
- Pandas / NumPy  
- SciPy  
- scikit-learn  
- Matplotlib  
- Jupyter Notebook
