from flask import Flask, request, jsonify
import torch
import torch.nn as nn
import numpy as np

app = Flask(__name__)

# EXACT SAME MODEL AS TRAINING
class PhishingModel(nn.Module):
    def __init__(self):
        super(PhishingModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(30, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

# Load trained federated model
model = PhishingModel()
model.load_state_dict(torch.load("federated_model.pth", map_location=torch.device('cpu')))
model.eval()

@app.route('/')
def home():
    return "CyberSmart Phishing Detection API is Running"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json["features"]
        
        features = np.array(data).astype(np.float32)
        features = torch.tensor(features).unsqueeze(0)

        with torch.no_grad():
            output = model(features)
            prediction = (output > 0.5).float().item()

        return jsonify({
            "prediction": int(prediction)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)