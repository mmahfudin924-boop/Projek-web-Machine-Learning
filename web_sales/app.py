import os
import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_sales.joblib")
model = joblib.load(MODEL_PATH)


@app.route("/", methods=["GET", "POST"])
def index():
  prediction = None
  error = None

  if request.method == "POST":
    try:
      tv = float(request.form["tv"])
      radio = float(request.form["radio"])
      newspaper = float(request.form["newspaper"])

      # Urutan fitur harus sama persis dengan saat training:
      # ['TV Ad Budget ($)', 'Radio Ad Budget ($)', 'Newspaper Ad Budget ($)']
      features = np.array([[tv, radio, newspaper]])
      pred_value = model.predict(features)[0]
      prediction = round(float(pred_value), 2)
    except ValueError:
      error = "Masukkan angka yang valid untuk semua budget iklan."

  return render_template("index.html", prediction=prediction, error=error)


if __name__ == "__main__":
  app.run(debug=False)