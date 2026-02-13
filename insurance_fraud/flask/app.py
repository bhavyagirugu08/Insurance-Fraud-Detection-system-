from flask import Flask, render_template, request
import joblib
import os
import numpy as np

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "dlc_model.pkl")
model = joblib.load(MODEL_PATH)

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/predict")
def predict():
    return render_template("predict.html")

@app.route("/result", methods=["POST"])
def result():
    features = [float(request.form.get(f, 0)) for f in request.form]
    prediction = model.predict([features])[0]

    status = "Legal Insurance Claim" if prediction == 0 else "Fraud Insurance Claim"
    return render_template("result.html", status=status)

if __name__ == "__main__":
    app.run(debug=True)
