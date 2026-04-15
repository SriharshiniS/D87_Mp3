from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("machine_model.pkl")

@app.route('/')
def home():
    return "Machine Failure Prediction API Running"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    features = np.array(data['features']).reshape(1, -1)

    prediction = model.predict(features)[0]

    result = "Failure Likely" if prediction == 1 else "No Failure"

    return jsonify({
        "prediction": result
    })

if __name__ == "__main__":
    app.run(debug=True)