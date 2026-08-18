from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os
import time
from pydantic import ValidationError

from src.validation import PredictionInput


app = Flask(__name__)

# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_PATH = os.path.join("models", "model.joblib")

model = None
model_load_error = None


# ============================================================
# LOAD SERIALIZED MODEL
# ============================================================

try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

except Exception as e:
    model_load_error = str(e)


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health", methods=["GET"])
def health():

    if model is None:
        return jsonify({
            "status": "unhealthy",
            "model_loaded": False,
            "error": model_load_error
        }), 503

    return jsonify({
        "status": "healthy",
        "model_loaded": True
    }), 200


# ============================================================
# PREDICTION ENDPOINT
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    # Check model
    if model is None:
        return jsonify({
            "error": "Model is not loaded",
            "details": model_load_error
        }), 503

    # Check JSON
    if not request.is_json:
        return jsonify({
            "error": "Request must contain JSON data"
        }), 400

    data = request.get_json()

    if data is None:
        return jsonify({
            "error": "Request body cannot be empty"
        }), 400

    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    try:
        validated_input = PredictionInput(**data)

    except ValidationError as e:
        return jsonify({
            "error": "Input validation failed",
            "details": e.errors()
        }), 422

    input_data = validated_input.to_dict()

    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    try:

        start_time = time.perf_counter()

        input_df = pd.DataFrame([input_data])

        prediction = model.predict(input_df)[0]

        probability = None

        # Check whether model supports probability prediction
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            if len(probabilities) > 1:
                probability = float(probabilities[1])

        end_time = time.perf_counter()

        latency_ms = (end_time - start_time) * 1000

        # Convert NumPy values to Python values
        if hasattr(prediction, "item"):
            prediction = prediction.item()

        response = {
            "prediction": str(prediction),
            "probability": (
                round(probability, 4)
                if probability is not None
                else None
            ),
            "latency_ms": round(latency_ms, 3)
        }

        return jsonify(response), 200

    except Exception as e:

        return jsonify({
            "error": "Prediction failed",
            "details": str(e)
        }), 500




# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(404)
def not_found(error):

    return jsonify({
        "error": "Endpoint not found"
    }), 404


@app.errorhandler(405)
def method_not_allowed(error):

    return jsonify({
        "error": "HTTP method not allowed"
    }), 405


@app.errorhandler(500)
def internal_server_error(error):

    return jsonify({
        "error": "Internal server error"
    }), 500


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )