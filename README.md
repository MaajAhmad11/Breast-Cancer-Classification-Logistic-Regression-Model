# Breast Cancer Classification using Logistic Regression

A supervised machine learning project designed to classify breast cancer tumors as either **Malignant (0)** or **Benign (1)** based on diagnostic features. Built using Python, Scikit-Learn, and Pandas, this model establishes a highly accurate baseline for medical binary classification tasks.

## 🚀 Performance Summary
* **Overall Accuracy:** 97.37%
* **Malignant Class (0) Precision:** 98% | **Recall:** 95%
* **Benign Class (1) Precision:** 97% | **Recall:** 99%

---

## 📊 Dataset Overview
The project utilizes the classic **Breast Cancer Wisconsin (Diagnostic) Dataset** sourced from `sklearn.datasets`. 
* **Total Samples:** 569 patients
* **Features:** 30 numeric, real-valued attributes (e.g., tumor radius, texture, perimeter, area, and smoothness)
* **Target Distribution:** 357 Benign (62.7%), 212 Malignant (37.3%)

---

## 🛠️ Workflow & Technical Steps

### 1. Exploratory Data Analysis (EDA)
* Verified data integrity (confirmed **0 missing values** across all 30 features).
* Analyzed class distribution to ensure the dataset was well-balanced for training.

### 2. Data Preprocessing
* **Train-Test Split:** Separated data into an 80% training set (455 samples) and a 20% validation set (114 samples) to ensure robust evaluation.
* **Feature Scaling:** Applied `StandardScaler` to normalize the numeric features to a mean of 0 and variance of 1. This is a critical step for Logistic Regression to prevent features with larger scales (like area) from overpowering smaller ones (like smoothness).

### 3. Model Training
* Implemented a supervised **Logistic Regression** classifier using Scikit-Learn.
* Fitted the model to the scaled training data (`X_train_scaled`, `y_train`).

### 4. Model Evaluation
Evaluated performance on the hidden test set using an accuracy metric, confusion matrix, and a detailed classification report to minimize critical false negatives.

---

## 📦 Saved Artifacts
To allow for seamless deployment without retraining, the following pipeline artifacts were serialized and saved using `joblib`:
* `logistic_regression_model.pkl` (The trained classifier)
* `tumor_scaler.pkl` (The exact scaler used to process training features)

---

## 💻 Tech Stack Used
* **Language:** Python
* **Libraries:** Scikit-Learn, Pandas, NumPy, Seaborn, Matplotlib, Joblib
* **Environment:** VS Code / Jupyter Notebooks
