import joblib
import numpy as np
import pandas as pd 
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
from preprocessing import parse_features

app = Flask(__name__)

model = joblib.load("artifacts/model.pkl")
scaler = joblib.load("artifacts/scaler.pkl")

EXPECTED_FEATURES = 6
CLASS_NAMES = {0: "Not Diabetic", 1: "Diabetic"}
FEATURE_ORDER = "chol, stab.glu, hdl, age, weight, ratio"
FEATURE_NAMES = ["chol", "stab.glu", "hdl", "age", "weight", "ratio"]

@app.route("/whatsapp", methods=["POST"])
def whatsapp_webhook():
    try:
        incoming = request.values.get("Body", "").strip()
        sender = request.values.get("From", "")
        print(f"\n[IN] Message from {sender}: {incoming}")

        resp = MessagingResponse()

        try:
            features = parse_features(incoming, EXPECTED_FEATURES)
        except ValueError as e:
            resp.message(
                f"Input error: {e}\n\n"
                f"Please send {EXPECTED_FEATURES} numbers in this order:\n"
                f"{FEATURE_ORDER}"
            )
            return str(resp)

        # Using DataFrame prevents the scikit-learn feature name crash
        X = pd.DataFrame([features], columns=FEATURE_NAMES)
        X_scaled = scaler.transform(X)

        predicted_array = model.predict(X_scaled)
        pred = int(predicted_array.item()) 
        
        proba_array = model.predict_proba(X_scaled)
        conf = float(proba_array.max()) * 100
        
        label = CLASS_NAMES.get(pred, "Unknown")

        answer = (
            f"Prediction: {label}\n"
            f"Confidence: {conf:.1f}%\n"
            f"Class index: {pred}"
        )
        resp.message(answer)
        print(f"[OUT] Replied with: {label}")
        return str(resp)
        
    except Exception as e:
        print(f"\n❌ CRASH ERROR: {e}\n")
        return "Server Error", 500

if __name__ == "__main__":
    app.run(debug=True)