
import os
import json
import joblib
import shap
import pandas as pd
import numpy as np

from flask import Flask, request, jsonify, render_template

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Load trained model
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "best_phishing_model.pkl"
)

FEATURE_PATH = os.path.join(
    BASE_DIR, "documentation", "required_features.json"
)

model = joblib.load(MODEL_PATH)

with open(FEATURE_PATH, "r") as f:
    required_features = json.load(f)

# Create SHAP explainer
rf_model = model.named_steps["model"]
explainer = shap.TreeExplainer(rf_model)


def prepare_input(data):

    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = pd.DataFrame(data)

    missing_features = [
        feature for feature in required_features
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    df = df[required_features]

    df = df.apply(pd.to_numeric, errors="coerce")

    if df.isnull().all(axis=1).any():
        raise ValueError("Input contains an empty or invalid row.")

    return df


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "model": "Random Forest",
        "required_features": len(required_features)
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not data:
            return jsonify({"error": "No input data provided"}), 400

        records = data.get("records", [])

        if not records:
            return jsonify({"error": "No records provided"}), 400

        input_df = prepare_input(records)

        predictions = model.predict(input_df)
        probabilities = model.predict_proba(input_df)[:, 1]

        results = []

        for prediction, probability in zip(
            predictions, probabilities
        ):

            results.append({
                "prediction": (
                    "Phishing" if prediction == 1 else "Legitimate"
                ),
                "class": int(prediction),
                "phishing_probability": round(
                    float(probability), 4
                )
            })

        return jsonify({
            "status": "success",
            "total_records": len(results),
            "results": results
        })

    except Exception as e:

        return jsonify({"error": str(e)}), 400


@app.route("/explain", methods=["POST"])
def explain():

    try:

        data = request.get_json()

        if not data:
            return jsonify({"error": "No input data provided"}), 400

        input_df = prepare_input([data])

        shap_values = explainer.shap_values(input_df)

        phishing_values = shap_values[0, :, 1]

        explanation = pd.DataFrame({
            "feature": required_features,
            "shap_value": phishing_values
        })

        explanation["absolute_importance"] = (
            explanation["shap_value"].abs()
        )

        explanation = explanation.sort_values(
            "absolute_importance",
            ascending=False
        ).head(10)

        return jsonify({
            "status": "success",
            "explanation": explanation.to_dict(
                orient="records"
            )
        })

    except Exception as e:

        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
