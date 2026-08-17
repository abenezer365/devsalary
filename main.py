"""
DevSalary - Terminal App
=========================
Loads the trained model and asks you a few quick questions in the
terminal, then predicts your expected salary in USD.

Run with:  python main.py
"""

import joblib
import pandas as pd

MODEL_PATH = "model/salary_model.pkl"

EXPERIENCE_LEVELS = {"1": "EN", "2": "MI", "3": "SE", "4": "EX"}
EMPLOYMENT_TYPES = {"1": "FT", "2": "PT", "3": "CT", "4": "FL"}
COMPANY_SIZES = {"1": "S", "2": "M", "3": "L"}
REMOTE_OPTIONS = {"1": 0, "2": 50, "3": 100}


def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["feature_columns"], bundle["job_titles"]


def ask_choice(question, options_dict):
    print(question)
    for key, value in options_dict.items():
        print(f"  {key}. {value}")
    choice = input("Your choice: ").strip()
    while choice not in options_dict:
        choice = input("Please type a valid number: ").strip()
    return options_dict[choice]


def ask_job_title(job_titles):
    print("What's your job title?")
    for i, title in enumerate(job_titles, start=1):
        print(f"  {i}. {title}")
    choice = input("Your choice (number): ").strip()
    while not choice.isdigit() or not (1 <= int(choice) <= len(job_titles)):
        choice = input("Please type a valid number: ").strip()
    return job_titles[int(choice) - 1]


def build_feature_row(feature_columns, experience_level, employment_type,
                       company_size, remote_ratio, job_title):
    # Start with all zeros, using the exact same columns the model was trained on
    row = {col: 0 for col in feature_columns}
    row["remote_ratio"] = remote_ratio

    def set_flag(prefix, value):
        col_name = f"{prefix}_{value}"
        if col_name in row:
            row[col_name] = 1

    set_flag("experience_level", experience_level)
    set_flag("employment_type", employment_type)
    set_flag("company_size", company_size)
    set_flag("job_title", job_title)

    return pd.DataFrame([row])[feature_columns]


def predict_salary(model, feature_columns, experience_level, employment_type,
                    company_size, remote_ratio, job_title):
    X = build_feature_row(feature_columns, experience_level, employment_type,
                           company_size, remote_ratio, job_title)
    prediction = model.predict(X)[0]
    return round(float(prediction), 2)


def main():
    print("=" * 50)
    print(" DevSalary - AI Salary Predictor for Tech Roles")
    print("=" * 50)
    print("Answer a few quick questions and I'll estimate your salary.\n")

    model, feature_columns, job_titles = load_model()

    experience_level = ask_choice(
        "\nYour experience level?",
        {"1": "EN (Entry)", "2": "MI (Mid)", "3": "SE (Senior)", "4": "EX (Executive)"},
    )
    experience_level = experience_level.split()[0]  # keep just the code, e.g. "EN"

    employment_type = ask_choice(
        "\nYour employment type?",
        {"1": "FT (Full-time)", "2": "PT (Part-time)", "3": "CT (Contract)", "4": "FL (Freelance)"},
    )
    employment_type = employment_type.split()[0]

    company_size = ask_choice(
        "\nCompany size?",
        {"1": "S (Small)", "2": "M (Medium)", "3": "L (Large)"},
    )
    company_size = company_size.split()[0]

    remote_ratio = ask_choice(
        "\nRemote work ratio?",
        {"1": "0 (No remote)", "2": "50 (Hybrid)", "3": "100 (Fully remote)"},
    )
    remote_ratio = int(remote_ratio.split()[0])

    print()
    job_title = ask_job_title(job_titles)

    salary = predict_salary(model, feature_columns, experience_level,
                             employment_type, company_size, remote_ratio, job_title)

    print("\n" + "-" * 50)
    print(f" Predicted Salary: ${salary:,.0f} USD / year")
    print("-" * 50)
    print("Note: This is an estimate from a model trained on ~3,700 real")
    print("tech salary records, not a guarantee.\n")


if __name__ == "__main__":
    main()
