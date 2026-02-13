# ===============================
# BREAST CANCER CLASSIFICATION
# Assignment Training Script
# ===============================

import pandas as pd
import numpy as np
import os
import joblib

# sklearn imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

# metrics
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import matthews_corrcoef
from sklearn.metrics import confusion_matrix

# ===============================
# STEP 1: CREATE MODELS FOLDER
# ===============================

if not os.path.exists("models"):
    os.makedirs("models")

# ===============================
# STEP 2: LOAD DATASET
# ===============================

columns = [
"index",
"id",
"diagnosis",
"radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean",
"compactness_mean","concavity_mean","concave_points_mean","symmetry_mean","fractal_dimension_mean",
"radius_se","texture_se","perimeter_se","area_se","smoothness_se",
"compactness_se","concavity_se","concave_points_se","symmetry_se","fractal_dimension_se",
"radius_worst","texture_worst","perimeter_worst","area_worst","smoothness_worst",
"compactness_worst","concavity_worst","concave_points_worst","symmetry_worst","fractal_dimension_worst"
]

df = pd.read_csv("wdbc.data.csv", names=columns, index_col=0)

print("Dataset shape:", df.shape)

# ===============================
# STEP 3: PREPROCESS DATA
# ===============================

# drop ID column
df.drop("id", axis=1, inplace=True)

# convert diagnosis to numeric
df["diagnosis"] = df["diagnosis"].map({"M":1, "B":0})

# split features and target
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# ===============================
# STEP 4: TRAIN TEST SPLIT
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)

# ===============================
# STEP 5: FEATURE SCALING
# ===============================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# save scaler
joblib.dump(scaler, "models/scaler.pkl")

# ===============================
# STEP 6: DEFINE MODELS
# ===============================

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "KNN":
        KNeighborsClassifier(n_neighbors=5),

    "Naive Bayes":
        GaussianNB(),

    "Random Forest":
        RandomForestClassifier(n_estimators=100, random_state=42),

    "XGBoost":
        XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

# ===============================
# STEP 7: TRAIN AND EVALUATE
# ===============================

results = []

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    # predictions
    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:,1]

    # metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    auc = roc_auc_score(y_test, y_prob)

    mcc = matthews_corrcoef(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
    print("AUC:", auc)
    print("MCC:", mcc)
    print("Confusion Matrix:\n", cm)

    # save model
    joblib.dump(model, f"models/{name}.pkl")

    # store results
    results.append([
        name,
        accuracy,
        auc,
        precision,
        recall,
        f1,
        mcc
    ])

# ===============================
# STEP 8: SAVE RESULTS TABLE
# ===============================

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "AUC Score",
        "Precision",
        "Recall",
        "F1 Score",
        "MCC Score"
    ]
)

print("\nFINAL RESULTS:")
print(results_df)

results_df.to_csv("models/model_results.csv", index=False)

print("\nAll models trained and saved successfully!")
