"""
DevSalary - API
================
Exposes the same model used in main.py as a simple REST API.

Run with:  python api.py
Then POST JSON to:  http://localhost:5000/predict

Example request body:
{
  "experience_level": "SE",
  "employment_type": "FT",
  "company_size": "M",
  "remote_ratio": 100,
  "job_title": "Data Scientist"
}
"""

from flask import Flask, request, jsonify
from devsalary.main import load_model, predict_salary

app = Flask(__name__)

# Load the model once when the API starts (not on every request)
model, feature_columns, job_titles = load_model()


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)

    required_fields = [
        "experience_level", "employment_type",
        "company_size", "remote_ratio", "job_title",
    ]
    missing = [f for f in required_fields if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    salary = predict_salary(
        model,
        feature_columns,
        data["experience_level"],
        data["employment_type"],
        data["company_size"],
        int(data["remote_ratio"]),
        data["job_title"],
    )

    return jsonify({
        "predicted_salary_usd": salary,
        "input": data,
    })


@app.route("/job-titles", methods=["GET"])
def get_job_titles():
    # Handy helper so API users know what values job_title accepts
    return jsonify({"job_titles": job_titles})


if __name__ == "__main__":
    print("DevSalary API running at http://localhost:5000")
    print("POST to /predict  |  GET /job-titles")
    app.run(debug=True, port=5000)
