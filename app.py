"""Flask backend for the Titanic survival predictor."""
import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__, static_folder=".", static_url_path="")

model = joblib.load("model.pkl")
FEATURE_ORDER = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    row = [[
        data["pclass"],
        data["sex"],
        data["age"],
        data["sibsp"],
        data["parch"],
        data["fare"],
        data["embarked"],
    ]]
    sample = pd.DataFrame(row, columns=FEATURE_ORDER)

    prediction = int(model.predict(sample)[0])
    probability = float(model.predict_proba(sample)[0][1])

    return jsonify({
        "survived": prediction == 1,
        "probability": probability,
    })


if __name__ == "__main__":
    app.run(debug=True, port=8000)
