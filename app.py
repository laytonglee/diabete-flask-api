from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os

# Load trained model
with open("gradient_boost.pkl", "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return "🚀 Diabetes Prediction API is running on AWS EC2"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    required_fields = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]

    # Check if all fields exist
    if not data or not all(field in data for field in required_fields):
        return jsonify({
            "error": "Missing required fields",
            "required_fields": required_fields
        }), 400

    try:
        # Convert inputs to float
        age = float(data["age"])
        bmi = float(data["bmi"])
        hba1c = float(data["HbA1c_level"])
        glucose = float(data["blood_glucose_level"])

        # Arrange in correct order for model
        features = np.array([[age, bmi, hba1c, glucose]])

        # Make prediction
        prediction = model.predict(features)

        return jsonify({
            "input": {
                "age": age,
                "bmi": bmi,
                "HbA1c_level": hba1c,
                "blood_glucose_level": glucose
            },
            "diabetes_prediction": int(prediction[0])
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # EC2 requires 0.0.0.0
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
