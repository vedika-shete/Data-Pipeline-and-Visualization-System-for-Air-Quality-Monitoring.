from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load models and encoder
with open("models/aqi_regression_model.pkl", "rb") as f:
    regression_model = pickle.load(f)

with open("models/aqi_classification_model.pkl", "rb") as f:
    classification_model = pickle.load(f)

with open("models/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [
            float(request.form["pm25"]),
            float(request.form["pm10"]),
            float(request.form["no2"]),
            float(request.form["so2"]),
            float(request.form["co"]),
            float(request.form["o3"]),
            float(request.form["nh3"])
        ]
        features = np.array(features).reshape(1, -1)

        # Regression Prediction
        aqi_value = regression_model.predict(features)[0]

        # Classification Prediction
        category_encoded = classification_model.predict(features)[0]
        category_label = label_encoder.inverse_transform([category_encoded])[0]

        return render_template("index.html", result=round(aqi_value, 2), category=category_label)

    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)