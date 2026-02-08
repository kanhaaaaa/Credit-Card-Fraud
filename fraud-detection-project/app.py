from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
from datetime import datetime

app = Flask(__name__)
CORS(app)

print("Loading models...")
try:
    rf_model = joblib.load('fraud_rf_model.pkl')
    gb_model = joblib.load('fraud_gb_model.pkl')
    lr_model = joblib.load('fraud_lr_model.pkl')
    scaler = joblib.load('fraud_scaler.pkl')
    le = joblib.load('fraud_label_encoder.pkl')
    print("Models loaded.\n")
except FileNotFoundError as e:
    print("Model file missing:", e)
    raise SystemExit

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json or {}

        amount = float(data.get("amount", 0))
        time_of_day = int(data.get("time", 0))
        merchant_category = data.get("merchant", "")
        days_since_last_tx = int(data.get("days", 0))
        distance_from_home = float(data.get("distance", 0))
        tx_count_30d = int(data.get("count", 0))

        if not merchant_category:
            return jsonify({"error": "Merchant category is required"}), 400

        try:
            merchant_encoded = le.transform([merchant_category])[0]
        except ValueError:
            return jsonify({"error": f"Unknown merchant category: {merchant_category}"}), 400

        features = np.array([[amount,
                              time_of_day,
                              merchant_encoded,
                              days_since_last_tx,
                              distance_from_home,
                              tx_count_30d]])

        features_scaled = scaler.transform(features)

        rf_prob = rf_model.predict_proba(features_scaled)[0][1]
        gb_prob = gb_model.predict_proba(features_scaled)[0][1]
        lr_prob = lr_model.predict_proba(features_scaled)[0][1]

        ensemble_prob = (rf_prob + gb_prob + lr_prob) / 3
        prediction = "FRAUD" if ensemble_prob > 0.5 else "LEGITIMATE"

        if ensemble_prob > 0.5:
            confidence = min(ensemble_prob * 100, 95)
        else:
            confidence = min((1 - ensemble_prob) * 100, 95)

        return jsonify({
            "fraud_probability": round(float(ensemble_prob) * 100, 2),
            "prediction": prediction,
            "confidence": round(float(confidence), 2),
            "rf_prob": round(float(rf_prob) * 100, 2),
            "gb_prob": round(float(gb_prob) * 100, 2),
            "lr_prob": round(float(lr_prob) * 100, 2),
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    print("Starting Flask on http://127.0.0.1:5000")
    app.run(debug=True, port=5000, use_reloader=False)