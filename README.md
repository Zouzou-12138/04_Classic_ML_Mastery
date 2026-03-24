# 🚀 Classic-ML-Mastery: The Complete Collection of Classic Machine Learning Algorithms in Practice

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-green)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> **Project Overview**: This repository is a systematic, hands-on guide to machine learning algorithms. Based on real-world business scenarios (such as Titanic survival prediction, telecom customer churn analysis, and handwritten digit recognition), it demonstrates the full workflow from data cleaning to model deployment. It covers core algorithms including **KNN, Linear Regression, Logistic Regression, Decision Trees, Naive Bayes, Ensemble Learning (RF, GBDT, AdaBoost, XGBoost), and KMeans**.

## 🌟 Project Highlights

- **Driven by Real Business Scenarios**: We avoid toy datasets. Instead, we use classic and business-relevant datasets like Boston Housing, Titanic, Telecom Churn, and Wine Quality.
- **End-to-End Workflow**: Each case study includes `Data Loading -> Preprocessing (Missing Values/Encoding) -> Feature Engineering -> Model Training -> Hyperparameter Tuning (GridSearch) -> Multi-dimensional Evaluation -> Visualization`.
- **Deep Dive into Ensemble Learning**: Beyond basic Bagging (Random Forest), we implement Boosting series (AdaBoost, GBDT, XGBoost) in depth, comparing the performance differences between single trees and ensemble models.

## 📚 Algorithm and Case Study Mapping

| Algorithm Category | Specific Algorithm | Corresponding Case File | Key Skills |
| :--- | :--- | :--- | :--- |
| **Regression Analysis** | Linear Regression (SGD) | `linear_regression_boston_housing.py` | Gradient Descent, Standardization, MSE/RMSE/MAE Evaluation |
| **Classification Basics** | KNN | `knn_handwritten_digit_recognition.py` | Distance Metrics, Normalization, Image Data Flattening |
| | Logistic Regression | `logistic_regression_telecom_churn.py` <br> `logistic_regression_streaming_user_prediction.py` | Binary Classification, Confusion Matrix, ROC/AUC, F1-Score, Handling Imbalanced Data |
| | Decision Tree (CART) | `decision_tree_titanic_cart_classification.py` | Pruning, Information Gain/Gini Impurity, Tree Visualization |
| | Naive Bayes | `naive_bayes_product_review_sentiment.py` | Text Tokenization (jieba), Stopword Removal, Term Frequency Matrix (CountVectorizer) |
| **Ensemble Learning** | Random Forest (Bagging) | `random_forest_algorithm_demo.py` | Parallel Training, Bootstrapping, Feature Importance |
| | AdaBoost | `adaboost_wine_case.py` | Sequential Training, Sample Weight Updates, Weak Classifier Weighting |
| | GBDT | `gbdt_titanic_case.py` | Fitting Negative Gradients (Residuals), Grid Search Tuning |
| | XGBoost | `xgboost_wine_quality_classification.py` | Second-order Taylor Expansion, Regularization, Multi-class Problems, Model Persistence |
| **Clustering Analysis** | KMeans | `kmeans_user_segmentation.py` | Elbow Method (SSE), Silhouette Score, Centroid Visualization |

## 📂 Directory Structure

```text
Classic-ML-Mastery/
├── README.md                 # Project documentation
├── requirements.txt          # Dependencies
├── src/                      # Refactored modular source code
│   ├── models/               # Algorithm implementations
├── cases/                    # Original practical case scripts (original filenames preserved)
│   ├── regression/           # Regression cases
│   ├── classification/       # Classification cases
│   ├── ensemble/             # Ensemble learning cases
│   └── clustering/           # Clustering cases
├── data/                     # Dataset storage


🛠️ Getting Started
1. Environment Setup

git clone https://github.com/YOUR_USERNAME/Classic-ML-Mastery.git
cd Classic-ML-Mastery
pip install -r requirements.txt