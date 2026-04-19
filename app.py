from flask import Flask, request, jsonify, render_template
import pickle
import nltk
import string
import numpy as np
from nltk.corpus import stopwords
from waitress import serve
app = Flask(__name__)
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# Load models
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
model_lr = pickle.load(open("model_lr.pkl", "rb"))
model_nb = pickle.load(open("model_nb.pkl", "rb"))

def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)
@app.route("/")
def home():
    return render_template("index.html")
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    model_type = data.get("model", "lr")

    if text.strip() == "":
        return jsonify({"error": "No text provided"}), 400
    try:
        text = clean_text(text)
        vector = vectorizer.transform([text])

        model = model_nb if model_type == "nb" else model_lr

        prediction = model.predict(vector)[0]

        if hasattr(model, "predict_proba"):
           prob = model.predict_proba(vector)[0]
           confidence = float(np.max(prob)) * 100
        else:
           prediction = model.predict(vector)[0]
           confidence = 100  # Default confidence for models without prob output

        result = "REAL NEWS" if prediction == 1 else "FAKE NEWS"

        return jsonify({
            "result": result,
            "confidence": round(confidence, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)


 