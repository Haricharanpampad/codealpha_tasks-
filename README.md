# CodeAlpha Machine Learning Internship

This repository contains the complete source code, notebooks, and evaluation artifacts for the **CodeAlpha Machine Learning Internship** tasks. Each project demonstrates end-to-end machine learning and deep learning workflows, including data preprocessing, feature engineering, model training, evaluation, and inference.

---

## Repository Structure

```text
CodeAlpha_MachineLearning/
├── Task1_Credit_Scoring/
│   ├── credit_scoring.py
│   └── roc_curve_comparison.png
├── Task2_Emotion_Recognition/
│   ├── emotion_recognition.ipynb
│   ├── training_history.png
│   ├── confusion_matrix.png
│   └── emotion_recognition_model.keras
├── Task3_Handwritten_Character_Recognition/
│   ├── CodeAlpha_Handwritten_Character_Recognition.ipynb
│   ├── training_history.png
│   ├── confusion_matrix.png
│   ├── sample_predictions.png
│   └── handwritten_character_recognition_cnn.keras
├── Task4_Disease_Prediction/
│   ├── CodeAlpha_Disease_Prediction.ipynb
│   ├── disease_roc_comparison.png
│   ├── disease_confusion_matrix.png
│   ├── disease_feature_importance.png
│   └── best_disease_prediction_model.pkl
├── requirements.txt
└── README.md
```

---

## Tasks Overview

### Task 1: Credit Scoring Model
* **Objective:** Predict an individual's creditworthiness (`good` vs. `bad` credit risk) using past financial history.
* **Dataset:** German Credit Data (`credit-g`), loaded directly from OpenML via `scikit-learn` (1,000 samples, 20 original features).
* **Feature Engineering:** Created `credit_per_month`, `age_to_duration_ratio`, and `is_high_credit` indicators.
* **Models Used:** Logistic Regression, Decision Tree, and Random Forest (wrapped in preprocessing pipelines with `SimpleImputer`, `StandardScaler`, and `OneHotEncoder`).
* **Evaluation Metrics:** Accuracy, Precision, Recall, F1-Score, ROC-AUC, and ROC Curve comparison (`roc_curve_comparison.png`).

---

### Task 2: Emotion Recognition from Speech
* **Objective:** Classify human emotions (neutral, calm, happy, sad, angry, fearful, disgust, surprised) from speech audio recordings.
* **Dataset:** [RAVDESS Emotional Speech Audio](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio) (`.wav` audio files).
* **Feature Extraction:** Extracted 40 Mel-Frequency Cepstral Coefficients (MFCCs) per audio clip using `librosa`.
* **Model Architecture:** Hybrid Deep Learning model combining `Conv1D`, `BatchNormalization`, `MaxPooling1D`, `Dropout`, and `LSTM` layers.
* **Evaluation & Inference:** Includes accuracy/loss training curves, classification report, confusion matrix, and a `predict_emotion()` helper function for single `.wav` file inference.

---

### Task 3: Handwritten Character Recognition
* **Objective:** Identify handwritten digits from grayscale images.
* **Dataset:** MNIST Handwritten Digits dataset, loaded directly via `tensorflow.keras.datasets.mnist` (60,000 training images, 10,000 test images).
* **Model Architecture:** Convolutional Neural Network (CNN) with stacked `Conv2D`, `BatchNormalization`, `MaxPooling2D`, `Dropout`, and `Dense` layers, trained with `EarlyStopping` and `ReduceLROnPlateau`.
* **Evaluation & Inference:** Outputs test accuracy, classification report, training curves, confusion matrix, visual sample predictions (`sample_predictions.png`), and a `predict_digit()` inference helper.

---

### Task 4: Disease Prediction from Medical Data
* **Objective:** Predict the likelihood of disease (malignant vs. benign) from structured clinical measurements.
* **Dataset:** Breast Cancer Wisconsin (Diagnostic) dataset from the UCI ML Repository, loaded directly via `sklearn.datasets.load_breast_cancer()`.
* **Models Used:** Logistic Regression, Support Vector Machine (SVM), Random Forest, and XGBoost.
* **Evaluation & Inference:** Compares all four models using Accuracy, Precision, Recall, F1-Score, and ROC-AUC. Generates a combined ROC curve, confusion matrix for the top model, top-10 Random Forest feature importances, and exports the best model to `best_disease_prediction_model.pkl`.

---

## Tech Stack & Dependencies

* **Language:** Python 3.10+
* **Data & ML:** `numpy`, `pandas`, `scikit-learn`, `xgboost`, `joblib`
* **Deep Learning:** `tensorflow` / `keras`
* **Audio Processing:** `librosa`
* **Visualization:** `matplotlib`, `seaborn`

---

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/CodeAlpha_MachineLearning.git
   cd CodeAlpha_MachineLearning
   ```

2. **Install the required packages:**
   ```bash
   pip install numpy pandas scikit-learn xgboost tensorflow librosa matplotlib seaborn joblib
   ```

3. **Run the projects:**
   * **Task 1, 3, and 4** automatically download their respective datasets when executed.
   * **Task 2** requires the RAVDESS dataset (`uwrfkaggler/ravdess-emotional-speech-audio`). Update `DATASET_PATH` in the notebook to point to your extracted RAVDESS directory before running.

---

## Acknowledgment

Completed as part of the **Machine Learning Internship** at **CodeAlpha** (`@CodeAlpha`).
