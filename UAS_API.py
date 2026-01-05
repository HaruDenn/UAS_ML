from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
import torch
from torchvision.models import resnet50, ResNet50_Weights
import torch.nn as nn
import json

app = Flask(__name__)
CORS(app)

# Load labels

with open("labels.json") as f:
    LABELS = json.load(f)

NUM_CLASSES = len(LABELS)

# Device

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Build model

weights = ResNet50_Weights.IMAGENET1K_V2
model = resnet50(weights=weights)

model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, NUM_CLASSES)
)

state = torch.load("resnet50_roadsigns.pth", map_location=device)
model.load_state_dict(state)

model.to(device)
model.eval()

# Transform SAME as training
transform = weights.transforms()

# Routes

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "file field is required"}), 400

    file = request.files["file"]

    try:
        image = Image.open(file.stream).convert("RGB")
    except UnidentifiedImageError:
        return jsonify({"error": "invalid image format"}), 400

    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)
        pred = probs.argmax(1).item()

    return jsonify({
        "label": LABELS[pred],
        "class_id": int(pred),
        "confidence": float(probs[0][pred])
    })


@app.route("/")
def home():
    return "API OK"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)