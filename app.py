from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)  # Allows your HTML page to call this API

# ─────────────────────────────────────────
# Load the trained model once at startup
# ─────────────────────────────────────────
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
print("Model loaded successfully ✓")

# ─────────────────────────────────────────
# Serve your tourism website
# ─────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

# ─────────────────────────────────────────
# Rain prediction endpoint
# Called by your HTML form via fetch()
# ─────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Extract the 6 features your form sends
        features = [
            float(data["MinTemp"]),
            float(data["MaxTemp"]),
            float(data["Humidity"]),
            float(data["Pressure"]),
            float(data["WindSpeed"]),
            float(data["CloudCover"]),
        ]

        input_array = np.array([features])

        # Get prediction (0 = No Rain, 1 = Rain)
        prediction = model.predict(input_array)[0]

        # Get confidence probability
        probability = model.predict_proba(input_array)[0]
        confidence = round(max(probability) * 100, 1)

        result = {
            "prediction": int(prediction),
            "label": "Rain Expected 🌧️" if prediction == 1 else "No Rain Expected ☀️",
            "confidence": confidence,
            "rain_probability": round(probability[1] * 100, 1),
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)