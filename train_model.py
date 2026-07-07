"""
train_model.py
--------------
Recreates the pipeline from Customer_Churn_Prediction_using_ML.ipynb:
1. Loads the Telco customer churn dataset
2. Cleans the data (drops customerID, fixes TotalCharges)
3. Label-encodes the target and categorical features
4. Balances the training data with SMOTE
5. Trains a RandomForestClassifier (the best model from the notebook)
6. Saves:
   - customer_churn_model.pkl  (dict with model + feature_names)
   - encoders.pkl              (dict of fitted LabelEncoders per column)

Run this once before launching the Streamlit app:
    python train_model.py
"""

import pickle

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_PATH = "Customer-Churn_datasheet.csv"
MODEL_PATH = "customer_churn_model.pkl"
ENCODERS_PATH = "encoders.pkl"
RANDOM_STATE = 42


def load_and_clean_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # customerID is not useful for modelling
    df = df.drop(columns=["customerID"])

    # TotalCharges has blank strings for a few rows -> treat as 0 and cast to float
    df["TotalCharges"] = df["TotalCharges"].replace({" ": "0.0"})
    df["TotalCharges"] = df["TotalCharges"].astype(float)

    return df


def main():
    print("Loading and cleaning data...")
    df = load_and_clean_data(DATA_PATH)

    # Encode target: Yes/No -> 1/0
    df["Churn"] = df["Churn"].replace({"Yes": 1, "No": 0})

    # Label-encode all remaining categorical (object) columns
    object_columns = df.select_dtypes(include="object").columns
    encoders = {}
    for column in object_columns:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        encoders[column] = le

    with open(ENCODERS_PATH, "wb") as f:
        pickle.dump(encoders, f)
    print(f"Saved encoders -> {ENCODERS_PATH}")

    # Split features / target
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # Balance the training set with SMOTE (as in the notebook)
    print("Applying SMOTE to balance training data...")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    # Train the RandomForest model (winner in the notebook's model comparison)
    print("Training RandomForestClassifier...")
    rfc = RandomForestClassifier(random_state=RANDOM_STATE)
    rfc.fit(X_train_smote, y_train_smote)

    # Evaluate
    y_test_pred = rfc.predict(X_test)
    print("\nAccuracy Score:", accuracy_score(y_test, y_test_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_test_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_test_pred))

    # Save model + feature names together, exactly like the notebook does
    model_data = {"model": rfc, "features_names": X.columns.tolist()}
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_data, f)
    print(f"\nSaved trained model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
