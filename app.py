from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load the SVM model
with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form["text"]
    prediction = model.predict([text])[0]
    return render_template("result.html", prediction=prediction)

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
