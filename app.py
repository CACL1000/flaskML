import numpy as np
from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))
names = pickle.load(open("names.pkl", "rb"))

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "API Online",
        "message": "Machine Learning API está funcionando!",
        "usage": {
            "endpoint": "/api/predict",
            "method": "POST",
            "description": "Envie dados em formato JSON para obter predições",
            "example_request": {
                "Content-Type": "application/json",
                "body": "Dados em formato JSON com as features do modelo"
            }
        },
        "version": "1.0"
    })
    
@app.route("/api/predict", methods=["POST"])
def results():
    data = request.get_json(force=True)
    pred = model.predict([np.array(list(data.values()))])
    output = names[pred[0]]
    return jsonify(output)
