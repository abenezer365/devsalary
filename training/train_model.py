"""
DevSalary - Model Training Script
==================================
This file trains a simple regression model that predicts a tech
worker's salary (in USD) based on a few basic details.

We follow simple MLOps steps, in order:
  1. Data Sourcing   -> load the raw CSV
  2. Data Cleaning   -> keep only useful columns, remove bad rows
  3. Feature Engineering -> turn text categories into numbers
  4. Train/Test Split
  5. Model Training
  6. Evaluation
  7. Save the model (so main.py / api.py can reuse it)

Run this file with:  python training/train_model.py
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# We keep only the most common job titles.
# Anything else gets grouped into "Other" -> keeps the model simple.
TOP_JOB_TITLES = [
    "Data Engineer",
    "Data Scientist",
    "Data Analyst",
    "Machine Learning Engineer",
    "Analytics Engineer",
    "Data Architect",
    "Research Scientist",
]

DATA_PATH = "data/ds_salaries.csv"
MODEL_PATH = "model/salary_model.pkl"


def step1_load_data():
    print("STEP 1: Data Sourcing -> loading data/ds_salaries.csv")
    df = pd.read_csv(DATA_PATH)
    print(f"  Loaded {len(df)} rows.")
    return df


def step2_clean_data(df):
    print("STEP 2: Data Cleaning")

    # Keep only the columns our model actually needs
    columns_we_need = [
        "experience_level",
        "employment_type",
        "remote_ratio",
        "company_size",
        "job_title",
        "salary_in_usd",
    ]
    df = df[columns_we_need].copy()

    # Drop any row with missing values (simple + safe for a beginner project)
    before = len(df)
    df = df.dropna()
    print(f"  Dropped {before - len(df)} rows with missing values.")

    # Group rare job titles into "Other" so the model doesn't get 90+ columns
    df["job_title"] = df["job_title"].apply(
        lambda title: title if title in TOP_JOB_TITLES else "Other"
    )

    # Remove extreme outlier salaries (very simple cleaning rule)
    before = len(df)
    df = df[(df["salary_in_usd"] > 10_000) & (df["salary_in_usd"] < 450_000)]
    print(f"  Removed {before - len(df)} extreme salary outliers.")

    print(f"  Final clean dataset size: {len(df)} rows.")
    return df


def step3_feature_engineering(df):
    print("STEP 3: Feature Engineering -> encoding categories to numbers")

    # One-hot encode the text/category columns
    df_encoded = pd.get_dummies(
        df,
        columns=["experience_level", "employment_type", "company_size", "job_title"],
    )

    X = df_encoded.drop(columns=["salary_in_usd"])
    y = df_encoded["salary_in_usd"]

    print(f"  Final feature columns ({len(X.columns)}): {list(X.columns)}")
    return X, y


def step4_split_data(X, y):
    print("STEP 4: Train/Test Split (80% train, 20% test)")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Train rows: {len(X_train)}  |  Test rows: {len(X_test)}")
    return X_train, X_test, y_train, y_test


def step5_train_model(X_train, y_train):
    print("STEP 5: Model Training -> RandomForestRegressor")
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    print("  Model trained.")
    return model


def step6_evaluate_model(model, X_test, y_test):
    print("STEP 6: Evaluation")
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    print(f"  Mean Absolute Error: ${mae:,.0f}")
    print(f"  R2 Score: {r2:.2f}")


def step7_save_model(model, feature_columns):
    print("STEP 7: Saving the model -> model/salary_model.pkl")
    # We save the model AND the exact list of feature columns.
    # main.py / api.py need the same columns, in the same order, to predict.
    bundle = {
        "model": model,
        "feature_columns": feature_columns,
        "job_titles": TOP_JOB_TITLES + ["Other"],
    }
    joblib.dump(bundle, MODEL_PATH)
    print("  Done!")


if __name__ == "__main__":
    df = step1_load_data()
    df = step2_clean_data(df)
    X, y = step3_feature_engineering(df)
    X_train, X_test, y_train, y_test = step4_split_data(X, y)
    model = step5_train_model(X_train, y_train)
    step6_evaluate_model(model, X_test, y_test)
    step7_save_model(model, list(X.columns))

    print("\nAll done! You can now run: python main.py")
